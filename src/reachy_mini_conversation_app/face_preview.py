"""Face Insight HTTP presentation for camera, identity, and attention snapshots."""

import sys
import json
import math
import time
import logging
import threading
from typing import Any, cast
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from collections.abc import Callable, Sequence

import cv2
import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.dashboard import DashboardRouter
from reachy_mini_conversation_app.camera_pipeline import PersonTrack
from reachy_mini_conversation_app.active_speaker_doa import FuseResult, DoAHintPoller
from reachy_mini_conversation_app.multiparty_attention import AttentionDryRunLog
from reachy_mini_conversation_app.attention.doa_history import get_doa_history


logger = logging.getLogger(__name__)

_PREVIEW_JPEG_QUALITY = 70
_PREVIEW_MAX_WIDTH = 960
_PREVIEW_STATIC = Path(__file__).resolve().parent / "static"


class FacePreview:
    """Serve the Face Insight UI and timestamped browser or SDK camera snapshots."""

    # Set by PeopleGaze.set_responding; read with a getattr default until then.
    _assistant_speaking: bool

    def __init__(
        self,
        on_vision_frame: Callable[[NDArray[np.uint8]], None] | None = None,
        dashboard: DashboardRouter | None = None,
    ) -> None:
        """Configure the HTTP preview and its observation inputs."""
        self._image: NDArray[np.uint8] | None = None
        self._frame_id = 0
        self._captured_at = 0.0
        self._tracks: list[dict[str, object]] = []
        self._hud: list[str] = []
        self._detections_stale = False
        self._camera_age = 0.0
        self._overlay_json = (
            b'{"width":1280,"height":720,"tracks":[],"hud":[],"source":"browser_h264",'
            b'"asd":{"state":"silence","speech_detected_raw":false,"speech_detected_held":false,'
            b'"active_ids":[],"active_names":[],"asd_backend":"doa_only","reason":"waiting"}}'
        )
        self._lock = threading.Lock()
        self._server: ThreadingHTTPServer | None = None
        self._on_vision_frame = on_vision_frame
        self._dashboard = dashboard or DashboardRouter()
        self._motion_stop_hook: Callable[[], dict[str, object]] | None = None
        self._vision_source = "browser_h264"
        import os

        self._camera_host = os.environ.get("REACHY_MINI_CAMERA_HOST", "192.168.1.141").strip() or "192.168.1.141"
        # The launcher selects SDK MJPEG or the standalone browser H.264 path.
        mode = os.environ.get("REACHY_MINI_PREVIEW_MODE", "h264").strip().lower()
        self._preview_mode = "mjpeg" if mode in {"mjpeg", "jpg", "jpeg", "sdk"} else "h264"
        # Lightweight DoA→face speaking hint (no LR-ASD / no second WebRTC).
        doa_url = f"http://{self._camera_host}:8000/api/state/doa"
        # Interval/timeout from REACHY_MINI_DOA_POLL_HZ / REACHY_MINI_DOA_HTTP_TIMEOUT_S.
        self._doa_hint = DoAHintPoller(doa_url)
        try:
            from reachy_mini_conversation_app.attention.voice_attention import (
                voice_attention_enabled,
            )

            _va_enabled = voice_attention_enabled()
        except Exception:
            _va_enabled = False
        self._voice_attention_overlay: dict[str, object] = {
            "enabled": _va_enabled,
            "motors": "off",
            "last_event": None,
            "note": "enabled reflects REACHY_MINI_VOICE_ATTENTION (not first transcript)",
        }
        try:
            from reachy_mini_conversation_app.audio.browser_robot_audio import (
                robot_audio_mode,
                browser_robot_audio_enabled,
            )

            self._robot_audio_mode = robot_audio_mode()
            self._robot_audio_enabled = browser_robot_audio_enabled()
        except Exception:
            self._robot_audio_mode = "off"
            self._robot_audio_enabled = False
        self._asd_overlay: dict[str, object] = {
            "state": "silence",
            "speech_detected_raw": False,
            "speech_detected_held": False,
            "doa_angle_rad": None,
            "doa_calibrated_rad": None,
            "doa_offset_rad": -0.40,
            "active_ids": [],
            "active_names": [],
            "reason": "",
            "asd_backend": "doa_only",
        }
        self._vad_speech = False
        self._multiparty_dryrun_log: AttentionDryRunLog | None = None

    def set_motion_stop_hook(self, hook: Callable[[], dict[str, object]] | None) -> None:
        """Wire user emergency-stop button → PeopleGaze.emergency_stop_motion."""
        self._motion_stop_hook = hook

    def set_multiparty_dryrun_log(self, log: AttentionDryRunLog | None) -> None:
        """Attach dry-run attention recorder for /attention_dryrun.* export routes."""
        self._multiparty_dryrun_log = log

    def set_doa_shadow(self, payload: dict[str, object]) -> None:
        """Store interval-only acoustic diagnostics for the overlay."""
        self._doa_shadow = payload

    def set_voice_attention(self, payload: dict[str, object] | None) -> None:
        """Publish wake-phrase × DoA dry-run snapshot into overlay.json."""
        self._voice_attention_overlay = dict(payload or {"enabled": False, "motors": "off"})

    def set_vision_source(self, source: str) -> None:
        """Label snapshots with the configured capture source."""
        self._vision_source = source

    def publish(
        self,
        frame: NDArray[np.uint8],
        tracks: list[PersonTrack] | Sequence[PersonTrack],
        *,
        detections_stale: bool = False,
        attention: object | None = None,
        camera_age: float = 0.0,
        frame_id: int = 0,
        captured_at: float = 0.0,
        multiparty: dict[str, object] | None = None,
        speaker: FuseResult | None = None,
    ) -> None:
        """Store a snapshot for HTTP clients."""
        image = np.asarray(frame)
        if image.ndim != 3 or image.shape[2] != 3:
            return
        height, width = image.shape[:2]
        gaze_id = getattr(attention, "gaze_target_id", None) if attention is not None else None
        addressee_id = getattr(attention, "addressee_id", None) if attention is not None else None
        speaker_id = getattr(attention, "speaker_id", None) if attention is not None else None
        tracks_by_id: dict[int, dict[str, object]] = {}
        for track in tracks:
            if not track.visible or track.provisional:
                continue
            x, y, box_w, box_h = track.bounding_box
            markers = []
            if track.id == gaze_id:
                markers.append("G")
            if track.id == addressee_id:
                markers.append("A")
            if track.id == speaker_id:
                markers.append("S")
            display_name = track.identity_name or f"Person {track.id}"
            tracks_by_id[track.id] = {
                "id": track.id,
                "name": display_name,
                "box": [int(x), int(y), int(box_w), int(box_h)],
                "markers": "".join(markers),
                "stale": bool(detections_stale),
                "named": track.identity_name is not None,
                "gaze": track.id == gaze_id,
                "landmarks": track.landmarks,
                "speaking": False,
            }
        overlay_tracks = list(tracks_by_id.values())
        # The detector owns speaker attribution; preview refreshes only render its result.
        hint = self._doa_hint.snapshot()
        try:
            active = tracks_by_id.keys() & speaker.active_ids if speaker is not None else set()
            score_by_id = {s.track_id: s for s in speaker.tracks} if speaker is not None else {}
            for tid, tr in tracks_by_id.items():
                speaking = tid in active
                tr["speaking"] = speaking
                scored = score_by_id.get(tid)
                if scored is not None:
                    tr["face_bearing_deg"] = round(math.degrees(scored.face_bearing_rad), 1)
                    tr["angular_error_deg"] = (
                        None if scored.angular_error_rad is None else round(math.degrees(scored.angular_error_rad), 1)
                    )
                    tr["decide_note"] = scored.decide_note
            active_names = [str(tr.get("name") or f"Person {tr['id']}") for tr in overlay_tracks if tr.get("speaking")]
            raw_speech = bool(hint.ok and hint.speech_detected)
            asd_overlay: dict[str, object] = {
                "state": speaker.state.value
                if speaker is not None
                else ("unknown_speaker" if raw_speech else "silence"),
                "speech_detected_raw": raw_speech,
                "vad_speech": self._vad_speech,
                "assistant_speaking": getattr(self, "_assistant_speaking", False),
                "speech_detected_held": speaker.speech_detected_held if speaker is not None else False,
                "doa_angle_rad": hint.angle_rad if hint.ok else None,
                "doa_calibrated_rad": speaker.doa_calibrated if speaker is not None else None,
                "doa_offset_rad": speaker.doa_offset_rad if speaker is not None else None,
                "active_ids": list(active),
                "active_names": active_names,
                "reason": speaker.reason if speaker is not None else "no_fresh_speaker_observation",
                "asd_backend": "doa_only",
                "neural_asd_available": False,
                "neural_asd_reason": (
                    "LR-ASD not wired on :8765; multi-face uses calibrated DoA with "
                    "angular-margin gate (ambiguous bearings stay unknown)"
                ),
                "doa_ok": hint.ok,
                "doa_error": hint.error,
                "doa_latency_ms": round(hint.latency_ms, 1),
            }
            # Phase A shared-DoA diagnostics (LIVE / STALE / UNAVAILABLE).
            try:
                obs = self._doa_hint.observation()
                doa_diag = obs.diagnostics()
                stamp = time.monotonic()
                doa_diag["history"] = [
                    {
                        "age_s": round(stamp - sample.mono_ts, 3),
                        "angle_rad": sample.angle_rad,
                        "speech_detected": sample.speech_detected,
                        "status": sample.status,
                    }
                    for sample in get_doa_history().samples_in_window(stamp - 3, stamp)
                ]
                doa_diag["interval_shadow"] = getattr(self, "_doa_shadow", {})
                # Enrich proposed gaze with current head pose when available.
                try:
                    from reachy_mini_conversation_app.attention.doa_geometry import (
                        proposed_gaze_payload,
                    )

                    head = None
                    # Face preview has no robot handle; world yaw filled by PeopleGaze voice path.
                    doa_diag["proposed_gaze"] = proposed_gaze_payload(
                        angle_rad=obs.angle_rad,
                        speech_detected=obs.speech_detected,
                        status=obs.status,
                        head_pose_4x4=head,
                    )
                except Exception:
                    pass
                asd_overlay["doa"] = doa_diag
            except Exception:  # noqa: BLE001 — diagnostics must never break overlay
                asd_overlay["doa"] = {"status": "UNAVAILABLE", "last_error": "diagnostics_failed"}
            va_pub = dict(self._voice_attention_overlay)
            try:
                from reachy_mini_conversation_app.attention.voice_attention import (
                    voice_attention_enabled,
                )

                # Always reflect the config flag — not whether a transcript arrived yet.
                va_pub["enabled"] = voice_attention_enabled()
            except Exception:
                pass
            va_pub.setdefault("motors", "off")
            asd_overlay["voice_attention"] = va_pub
            try:
                from reachy_mini_conversation_app.audio.browser_robot_audio import (
                    get_browser_audio_slot,
                )

                asd_overlay["robot_mic"] = get_browser_audio_slot().diagnostics()
            except Exception:
                asd_overlay["robot_mic"] = {
                    "mode": getattr(self, "_robot_audio_mode", "off"),
                    "enabled": bool(getattr(self, "_robot_audio_enabled", False)),
                    "connected": False,
                    "link_status": "DISCONNECTED",
                }
        except Exception as exc:  # noqa: BLE001 — never break overlay publish
            logger.debug("ASD overlay render skipped: %s", exc)
            asd_overlay = dict(self._asd_overlay)
            asd_overlay["reason"] = "diagnostics_failed"
        source = self._vision_source
        hud = [
            f"source={source}  frame={frame_id}  age={camera_age:.2f}s",
            (
                "BGR grabbed from native H.264 preview (same pixels as video)"
                if source == "browser_h264"
                else "BGR from Reachy Mini Wireless WebRTC (SDK appsink)"
            ),
        ]
        if camera_age >= 0.5:
            hud.append("CAMERA GAP — waiting for vision frame")
        if detections_stale:
            hud.append("STALE BOXES (last YOLO)")
        if attention is not None:
            state = getattr(attention, "state", "?")
            reason = getattr(attention, "reason", "")
            switch_age = time.monotonic() - float(getattr(attention, "last_target_change", 0.0) or 0.0)
            hud.append(
                f"state={state}  speaker={speaker_id or 'unknown'}  "
                f"addressee={addressee_id or '-'}  gaze={gaze_id or '-'}"
            )
            hud.append(f"why={reason}  switch={switch_age:.1f}s ago")
        speaking_names: Any = asd_overlay.get("active_names") or []
        if speaking_names:
            hud.append("speaking: " + ", ".join(str(n) for n in speaking_names))
        else:
            hud.append(f"speaking: — ({asd_overlay.get('state', 'silence')})")
        try:
            from .face_embeddings import face_backend as _face_backend

            backend_name = _face_backend()
        except Exception:
            backend_name = "unknown"
        mp = multiparty if isinstance(multiparty, dict) else {}
        if mp:
            hud.append(
                f"multiparty={'ON' if mp.get('enabled') else 'dry-run'} "
                f"actual={mp.get('actual_gaze_track_id')} proposed={mp.get('proposed_gaze_track_id')} "
                f"why={mp.get('reason')} suppress={mp.get('suppressed_reason') or 'none'}"
            )
            src = mp.get("speaker_source")
            verified = "verified" if mp.get("speaker_verified") else "NOT verified"
            hud.append(
                f"speaker_src={src} ({verified}) speaker={mp.get('speaker_track_id')} "
                f"addressee={mp.get('addressee_track_id')} n={mp.get('visible_count')}"
            )
        payload = {
            "width": int(width),
            "height": int(height),
            "tracks": overlay_tracks,
            "hud": hud,
            "camera_age": float(camera_age),
            "frame_id": int(frame_id),
            "source": source,
            "face_backend": backend_name,
            "asd": asd_overlay,
            "multiparty": mp,
        }
        with self._lock:
            self._image = image
            self._frame_id = int(frame_id)
            self._captured_at = float(captured_at) if captured_at else time.monotonic()
            self._tracks = overlay_tracks
            self._hud = hud
            self._detections_stale = bool(detections_stale)
            self._camera_age = float(camera_age)
            self._asd_overlay = asd_overlay
            self._overlay_json = json.dumps(payload, separators=(",", ":")).encode("utf-8")

    def jpeg_snapshot(self, *, annotated: bool = False) -> bytes:
        """Encode the newest stored SDK frame (raw or with boxes)."""
        return self._encode_latest(annotated=annotated)

    def _encode_latest(self, *, annotated: bool) -> bytes:
        """Encode one SDK frame. Raw path avoids box drawing and extra HUD copies."""
        with self._lock:
            image = self._image
            tracks = list(self._tracks) if annotated else []
            hud = list(self._hud) if annotated else []
            frame_id = self._frame_id
            captured_at = self._captured_at
            stale = self._detections_stale
        if image is None:
            return b""
        canvas: NDArray[Any] = image
        height, width = canvas.shape[:2]
        scale = 1.0
        if width > _PREVIEW_MAX_WIDTH:
            scale = _PREVIEW_MAX_WIDTH / float(width)
            new_w = _PREVIEW_MAX_WIDTH
            new_h = max(1, int(round(height * scale)))
            canvas = cv2.resize(canvas, (new_w, new_h), interpolation=cv2.INTER_AREA)
        if annotated:
            canvas = canvas.copy()
            for track in tracks:
                box = track.get("box")
                if not isinstance(box, list) or len(box) < 4:
                    continue
                x, y, box_w, box_h = (int(round(float(v) * scale)) for v in box[:4])
                speaking = bool(track.get("speaking"))
                if speaking:
                    color = (80, 210, 80)
                elif track.get("stale") or stale:
                    color = (85, 85, 255)
                elif track.get("gaze"):
                    color = (255, 220, 0)
                elif track.get("named"):
                    color = (40, 200, 40)
                else:
                    color = (255, 180, 0)
                cv2.rectangle(canvas, (x, y), (x + box_w, y + box_h), color, 2)
                # Session track ids climb as faces leave/re-enter; don't show them on named people.
                name = track.get("name") or "?"
                tid = track.get("id", "?")
                mark = track.get("markers") or ""
                prefix = f"[{mark}] " if mark else ""
                base = f"{prefix}{name}" if name not in {"?", "Unknown", None} else f"{prefix}Person {tid}"
                label = f"{base} speaking" if speaking else base
                cv2.putText(
                    canvas,
                    label.strip(),
                    (x, max(16, y - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    color,
                    1,
                    cv2.LINE_AA,
                )
            age_ms = 1000.0 * max(0.0, time.monotonic() - captured_at) if captured_at else 0.0
            cv2.putText(
                canvas,
                f"annotated  frame={frame_id}  age={age_ms:.0f}ms",
                (10, 24),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (240, 240, 240),
                1,
                cv2.LINE_AA,
            )
            y_hud = 46
            for line in hud[:4]:
                cv2.putText(
                    canvas,
                    line[:90],
                    (10, y_hud),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (200, 200, 200),
                    1,
                    cv2.LINE_AA,
                )
                y_hud += 18
        ok, encoded = cv2.imencode(
            ".jpg",
            canvas,
            [int(cv2.IMWRITE_JPEG_QUALITY), _PREVIEW_JPEG_QUALITY],
        )
        if not ok:
            return b""
        return encoded.tobytes()

    def _page_html(self) -> bytes:
        """Render Face Insight over the configured camera transport."""
        sdk_preview = self._preview_mode == "mjpeg"
        media = (
            '<img id="live" alt="Reachy camera" src="/raw.mjpg"/>'
            if sdk_preview
            else '<video id="live" autoplay playsinline muted disablepictureinpicture></video>'
        )
        camera_description = "SDK camera · MJPEG preview" if sdk_preview else "Browser camera · H.264 preview"
        browser_import = "" if sdk_preview else 'import GstWebRTCAPI from "/static/gstwebrtc-api.esm.js";'
        browser_webrtc = (
            ""
            if sdk_preview
            else """if (!SDK_PREVIEW) {
  const api = new GstWebRTCAPI({
    signalingServerUrl: "ws://" + host + ":8443",
    meta: { name: "reachy-face-preview" },
    webrtcConfig: { iceTransportPolicy: "all", bundlePolicy: "max-bundle" },
  });
  api.registerConnectionListener({
    connected(id) { setStatus("signaling ok — waiting for robot camera…"); },
    disconnected() { setStatus("signaling disconnected", false); session = null; },
  });
  api.registerPeerListener({ producerAdded(producer) { attachProducer(api, producer); } });
  for (const producer of api.getAvailableProducers()) attachProducer(api, producer);
}
"""
        )
        host = json.dumps(self._camera_host)
        robot_audio = "true" if getattr(self, "_robot_audio_enabled", False) else "false"
        robot_audio_mode = json.dumps(getattr(self, "_robot_audio_mode", "off"))
        return f"""<!doctype html>
<html><head>
<meta charset="utf-8"/>
<title>Reachy Mini · face insight</title>
<style>
  :root {{ --bg:#0b0d10; --panel:#151a21; --text:#e8eef7; --muted:#9aa7b8; --accent:#3dd6c6; --warn:#f0a060; }}
  html,body{{margin:0;background:var(--bg);color:var(--text);font:14px/1.45 "IBM Plex Sans",system-ui,sans-serif;height:100%}}
  #layout{{display:grid;grid-template-columns:1fr 320px;height:100vh}}
  #stage{{position:relative;background:#000;min-width:0}}
  #live,#boxes{{position:absolute;inset:0;width:100%;height:100%;object-fit:contain}}
  #live{{transform:scaleX(-1)}}
  #boxes{{pointer-events:auto;background:transparent}}
  #side{{background:var(--panel);padding:16px;overflow:auto;border-left:1px solid #243041}}
  h1{{font:600 16px/1.2 "IBM Plex Sans",system-ui,sans-serif;margin:0 0 8px}}
  .muted{{color:var(--muted)}}
  .stat{{display:flex;justify-content:space-between;gap:8px;padding:4px 0;border-bottom:1px solid #243041}}
  .stat b{{font-variant-numeric:tabular-nums}}
  label{{display:block;margin:12px 0 4px;color:var(--muted);font-size:12px}}
  input,select,button{{width:100%;box-sizing:border-box;padding:8px 10px;border-radius:6px;border:1px solid #334155;background:#0f141b;color:var(--text)}}
  button{{background:#1d4f4a;border-color:#2a7a70;cursor:pointer;margin-top:8px}}
  button.secondary{{background:#1a2330}}
  #status{{margin:8px 0;color:var(--accent)}}
  #status.bad{{color:#f88}}
  #tracks{{margin-top:12px}}
  #faceNav{{display:flex;gap:6px;margin-bottom:12px}}
  #faceNav button{{background:#1a2330;margin:0;padding:7px 5px}}
  #faceNav button[aria-pressed="true"]{{background:#1d4f4a;border-color:var(--accent)}}
  .track{{padding:8px;border:1px solid #334155;border-radius:6px;margin-bottom:8px;cursor:pointer}}
  .track.selected{{border-color:var(--accent)}}
  .track.speaking{{border-color:#3dd68c;color:#3dd68c;font-weight:600}}
  #asdState{{font:600 15px/1.2 "IBM Plex Sans",system-ui,sans-serif;color:#3dd68c;margin:8px 0 4px}}
  details.mp{{margin-top:14px;padding-top:10px;border-top:1px solid #243041}}
  details.mp summary{{cursor:pointer;color:var(--muted);font-size:12px}}
  #mpPeople .row{{font-size:12px;padding:4px 0;border-bottom:1px solid #1c2530}}
  a{{color:var(--accent)}}
  .warn{{color:var(--warn);font-size:12px;margin-top:12px}}
  #gallery li{{cursor:pointer;padding:6px 8px;border-radius:6px;list-style:none}}
  #gallery li:hover,#gallery li[aria-selected="true"]{{background:#1a2330}}
  #samples table{{width:100%;border-collapse:collapse;font-size:12px}}
  #samples td,#samples th{{padding:4px;border-bottom:1px solid #243041;text-align:left}}
  #samples td button{{margin:0;padding:3px 6px;width:auto}}
  button.danger{{background:#5a1d24;border-color:#8a2a36}}
  .odd{{color:var(--warn)}}
</style>
</head><body>
<div id="layout">
  <div id="stage">
    {media}
    <canvas id="boxes"></canvas>
  </div>
  <aside id="side">
    <h1>Face Insight</h1>
    <nav id="faceNav" aria-label="Face Insight views">
      <button type="button" data-view="faceLivePanel" aria-pressed="true">Live</button>
      <button type="button" data-view="faceGalleryPanel" aria-pressed="false">Gallery</button>
      <button type="button" data-view="faceLogs" aria-pressed="false">Timeline</button>
      <button type="button" data-view="faceLearning" aria-pressed="false">Audio-Visual Learning</button>
    </nav>
    <button id="emergencyStop" style="background:#b00020;color:#fff;font-weight:700;margin-left:8px;">STOP MOTION</button>
    <span id="emergencyStopStatus" style="margin-left:8px;font-size:12px;opacity:0.85;"></span>
    <div id="faceControls">
      <label for="gazeMode">Head tracking</label>
      <select id="gazeMode" disabled>
        <option value="off">Off</option>
        <option value="face">Follow faces</option>
        <option value="voice">Turn toward voice</option>
        <option value="social">Social group gaze</option>
        <option value="shadow">Shadow mode</option>
      </select>
      <button id="applyGazeMode" type="button" disabled>Apply tracking mode</button>
      <label><input id="offscreenVoice" type="checkbox" disabled> Allow one off-camera “Hey Reachy” turn</label>
      <div id="gazeBehavior" role="status" aria-live="polite" style="font-weight:800;font-size:1.25em">Gaze idle</div>
      <div id="gazeFeedback" style="display:flex;gap:6px;align-items:center;flex-wrap:wrap;margin:6px 0">
        <button id="badGaze" type="button" style="font-weight:700">👎 Bad gaze</button>
        <select id="badGazeDesired" aria-label="What it should have done">
          <option value="">Should have… (optional)</option>
          <option value="look_at_speaker">Looked at the speaker</option>
          <option value="maintain">Kept the current person</option>
          <option value="switch">Switched to someone else</option>
          <option value="glance_cohost">Glanced at the co-host</option>
          <option value="address_audience">Addressed the audience</option>
          <option value="turn_taking">Turn-taking between people</option>
          <option value="crowd_pan">Panned the crowd</option>
          <option value="wait">Waited / stayed still</option>
        </select>
        <input id="badGazeNote" type="text" maxlength="500" placeholder="Note (optional): what should it have done?" style="flex:1;min-width:14em"/>
        <span id="badGazeStatus" class="muted" role="status" aria-live="polite"></span>
      </div>
      <details id="neuralAttention" style="margin:6px 0;padding:6px 8px;border:1px solid #8884;border-radius:6px">
        <summary style="font-weight:700">Neural Attention <span id="neuralMode" class="muted"></span></summary>
        <div class="muted" style="font-size:0.85em">Read-only. Learned models never move the robot; the rule policy chooses every gaze target.</div>
        <div id="neuralBody" style="font-size:0.95em;margin-top:4px">Loading…</div>
      </details>
      <div id="liveTranscript" aria-live="polite" style="margin:6px 0;padding:6px 8px;border:1px solid #8884;border-radius:6px;max-height:11em;overflow-y:auto;font-size:0.95em">
        <div class="muted" style="font-size:0.8em">Live transcript</div>
        <div id="transcriptLines"></div>
        <div id="transcriptPartial" style="font-style:italic"></div>
      </div>
      <div id="voiceTrialStatus" role="status" style="font-weight:700"></div>
      <div id="gazeStatus" class="muted" aria-live="polite"></div>
      <button id="tourToggle" type="button" disabled>Start PARCS tour</button>
      <div id="controlStatus" role="status" class="muted"></div>
    </div>
    <section id="faceLivePanel">
    <p class="muted">{camera_description}</p>
    <div id="status">connecting…</div>
    <div id="asdState">speaking: —</div>
    <div class="stat"><span>VAD</span><b id="liveVad">—</b></div>
    <div class="stat"><span>Detected speaker</span><b id="liveSpeaker">UNKNOWN</b></div>
    <div class="stat"><span>Directional face</span><b id="liveDirection">UNKNOWN</b></div>
    <div class="stat"><span>PARCS tour</span><b id="tourState">—</b></div>
    <div class="stat"><span>PARCS addressee</span><b id="liveAddressee">—</b></div>
    <div class="stat"><span>Proposed social gaze</span><b id="liveGaze">—</b></div>
    <div class="stat"><span>Neural ASD</span><b id="neural">unavailable</b></div>
    <div class="stat"><span>Speech raw / held</span><b id="speech">—</b></div>
    <div class="stat"><span>Robot mic</span><b id="robotMic">—</b></div>
    <div class="stat"><span>Latest words</span><b id="lastWords">—</b></div>
    <div class="stat"><span>Wake phrase</span><b id="wakePhrase">—</b></div>
    <h1 style="margin-top:14px;font-size:13px">Sound direction</h1>
    <p class="muted" style="font-size:11px;margin:0 0 6px">ReSpeaker / XVF3800 · 0°=LEFT · 90°=FRONT · 180°=RIGHT · head-relative · no fake confidence</p>
    <canvas id="doaCompass" width="280" height="160" style="width:100%;background:#0f141b;border:1px solid #334155;border-radius:6px"></canvas>
    <pre id="doaConsole" class="muted" style="font:11px/1.35 ui-monospace,Menlo,monospace;white-space:pre-wrap;margin:8px 0;min-height:5.5em;background:#0f141b;padding:8px;border-radius:6px;border:1px solid #1c2530">waiting for DoA…</pre>
    <div class="stat"><span>DoA status</span><b id="doaStatus">—</b></div>
    <div class="stat"><span>DoA rad / deg / bin</span><b id="doaAngles">—</b></div>
      <label class="muted"><input type="checkbox" id="doaReflected" checked> Preview reflected direction (provisional)</label>
    <div class="stat"><span>DoA age / latency</span><b id="doaAge">—</b></div>
    <div class="stat"><span>DoA polls ok/fail/timeout</span><b id="doaCounts">—</b></div>
    <div class="stat"><span>Last speech angle</span><b id="doaLastSpeech">—</b></div>
    <div class="stat"><span>Proposed gaze yaw</span><b id="doaGaze">—</b></div>
    <div class="stat"><span>Audio/DoA align</span><b id="doaAlign">—</b></div>
    <div class="stat"><span>Voice attention</span><b id="voiceAttn">off</b></div>
    <div class="stat"><span>Attention reason</span><b id="attnReason">—</b></div>
    <div class="stat"><span>DoA cal</span><b id="doacal">—</b></div>
    <div class="stat"><span>ASD state</span><b id="asd">—</b></div>
    <div class="stat"><span>Backend</span><b id="backend">—</b></div>
    <div class="stat"><span>Source</span><b id="source">—</b></div>
    <div class="stat"><span>Frame age</span><b id="age">—</b></div>
    <div class="stat"><span>Frame id</span><b id="fid">—</b></div>
    <div id="tracks"></div>
    </section>
    <section id="faceGalleryPanel" hidden>
      <h2>Face gallery <span id="galleryCount"></span></h2>
      <ul id="gallery" aria-live="polite"></ul>
      <div id="samples" hidden>
        <h3 id="samplesTitle"></h3>
        <p class="muted" style="font-size:12px">Only face templates are stored, not photos. "Match" is how similar a sample is to this person's other samples; a low one (orange) may be someone else's face.</p>
        <table><thead><tr><th>#</th><th>Saved</th><th>Source</th><th>Match</th><th></th></tr></thead><tbody id="sampleRows"></tbody></table>
        <button id="forgetPerson" class="danger" type="button">Delete this whole person</button>
      </div>
      <button id="refreshPeople" class="secondary">Refresh gallery</button>
    <label>Name for selected track</label>
    <input id="name" placeholder="e.g. Sraghvi" value="Sraghvi"/>
    <button id="enroll">Enroll selected track</button>
    </section>
    <section id="faceLearning" hidden>
      <p id="learningStatus" aria-live="polite"></p>
      <button id="learningRefresh" type="button">Refresh</button>
      <button id="learningRollback" type="button">Undo last update</button>
      <button id="learningReset" type="button">Restore baseline</button>
      <div id="learningRows"></div>
    </section>
    <section id="faceLogs" hidden>
      <h2>Decision timeline</h2>
      <button id="refreshFaceLogs" class="secondary">Refresh logs</button>
      <div id="faceLogRows" aria-live="polite"></div>
    <details class="mp">
      <summary>Social Attention dry-run (optional)</summary>
      <div class="stat"><span>Mode</span><b id="mpMode">dry-run</b></div>
      <div class="stat"><span>ACTUAL / PROPOSED</span><b id="mpActual">— / —</b></div>
      <div class="stat"><span>Reason</span><b id="mpWhy">—</b></div>
      <div class="stat"><span>Speaker src</span><b id="mpSpkSrc">none</b></div>
      <pre id="socialAttention" class="muted"></pre>
      <div id="mpPeople" class="muted">No multiparty rows yet</div>
      <div id="mpEvents" class="muted" style="max-height:120px;overflow:auto;font-size:11px;white-space:pre-wrap">No events yet</div>
      <p class="muted" style="font-size:11px">Export: <a href="/attention_dryrun.json" target="_blank">JSON</a> · <a href="/attention_dryrun.jsonl" target="_blank">JSONL</a></p>
    </details>
    </section>
  </aside>
</div>
<script type="module">
{browser_import}
const host = {host};
const SDK_PREVIEW = {json.dumps(sdk_preview)};
const ROBOT_AUDIO = {robot_audio};
const ROBOT_AUDIO_MODE = {robot_audio_mode};
const video = document.getElementById("live");
// Reconnect the camera stream after an app restart or a dropped connection (operator 2026-12-07).
function reconnectVideo() {{ video.src = "/raw.mjpg?t=" + Date.now(); }}
video.addEventListener("error", () => setTimeout(reconnectVideo, 1000));
let streamFrameId = -1;
setInterval(async () => {{
  try {{
    const d = await (await fetch("/overlay.json", {{ cache: "no-store" }})).json();
    if (typeof d.frame_id === "number") {{
      if (d.frame_id < streamFrameId) reconnectVideo();  // Frame counter reset: the app restarted.
      streamFrameId = d.frame_id;
    }}
  }} catch (e) {{ setTimeout(reconnectVideo, 1000); }}
}}, 3000);
const canvas = document.getElementById("boxes");
const ctx = canvas.getContext("2d");
const status = document.getElementById("status");
const grabCanvas = document.createElement("canvas");
let session = null;
let visionBusy = false;
let lastVisionPost = 0;
let visionOk = 0;
let selectedTrack = null;
let lastOverlay = null;
let sessionReady = false;
let audioCtx = null;
let audioWorkletNode = null;
let audioTrack = null;
let micSilentGain = null;
let robotMicPrimeEl = null;
let micPostBusy = false;
let micChunksOk = 0;
let micPendingPcm = null;
let micPendingMeta = null;
let micLastRms = 0;
let micCaptureRate = 0;

function setStatus(text, ok=true) {{
  status.textContent = text;
  status.className = ok ? "" : "bad";
}}
async function ensureSession() {{
  if (sessionReady) return true;
  try {{
    const res = await fetch("/api/session/open", {{ method: "POST", credentials: "same-origin" }});
    sessionReady = res.ok;
    return sessionReady;
  }} catch (_) {{
    return false;
  }}
}}
ensureSession();
const gazeMode = document.getElementById("gazeMode");
const offscreenVoice = document.getElementById("offscreenVoice");
const wakeTurnModes = new Set(["face", "voice", "social"]);
let offscreenAvailable = false;
const tourToggle = document.getElementById("tourToggle");
const controlStatus = document.getElementById("controlStatus");
const applyGaze = document.getElementById("applyGazeMode");
const gazeStatus = document.getElementById("gazeStatus");
const voiceTrialStatus = document.getElementById("voiceTrialStatus");
const gazeBehavior = document.getElementById("gazeBehavior");
// "Bad gaze": stamps this moment (plus the optional note) into the policy log for training (operator 2026-12-07).
const badGaze = document.getElementById("badGaze");
const badGazeNote = document.getElementById("badGazeNote");
const badGazeStatus = document.getElementById("badGazeStatus");
async function sendBadGaze() {{
  badGaze.disabled = true;
  try {{
    const res = await fetch("/api/gaze-feedback", {{
      method: "POST", headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ note: badGazeNote.value, desired: document.getElementById("badGazeDesired").value }}),
    }});
    const result = await res.json();
    if (!res.ok || !result.ok) throw new Error(result.error || "Could not save");
    badGazeStatus.textContent = "Saved " + new Date().toLocaleTimeString() + " (was: " + (result.behaviour || "idle") + ")";
    badGazeNote.value = "";
    document.getElementById("badGazeDesired").value = "";
  }} catch (error) {{
    badGazeStatus.textContent = error.message;
  }} finally {{
    badGaze.disabled = false;
  }}
}}
badGaze.addEventListener("click", sendBadGaze);
// Neural Attention (read-only): policy mode and the shadow process's predictions.
function neuralText(value) {{ return value === null || value === undefined ? "—" : String(value); }}
async function refreshNeural() {{
  const body = document.getElementById("neuralBody");
  try {{
    const res = await fetch("/api/neural-attention", {{ cache: "no-store" }});
    const s = await res.json();
    const mode = s.policy_mode || {{}};
    document.getElementById("neuralMode").textContent = "— policy: " + neuralText(mode.effective) +
      (mode.requested !== mode.effective ? " (requested " + neuralText(mode.requested) + ")" : "");
    const rows = [];
    if (mode.reason) rows.push(["Note", mode.reason]);
    const sh = s.shadow;
    if (!sh) {{
      rows.push(["Shadow", s.shadow_error || "no status"]);
    }} else {{
      rows.push(["Shadow", sh.stale ? "stale (" + sh.age_s + " s old)" : "live"]);
      rows.push(["Rule behaviour", neuralText(sh.rule)]);
      for (const [name, p] of Object.entries(sh.models || {{}})) {{
        rows.push([name.toUpperCase(), neuralText(p.label) + " (" + Math.round(100 * (p.confidence || 0)) + "%)" +
          (p.agrees ? " ✓" : " ✗") + " · agreement " + Math.round(100 * (p.agreement || 0)) + "%"]);
      }}
      if (sh.arbiter) rows.push(["Hybrid would", neuralText(sh.arbiter.would) + " — " + neuralText(sh.arbiter.reason) + " (not applied)"]);
    }}
    body.replaceChildren(...rows.map(([k, v]) => {{
      const div = document.createElement("div");
      const b = document.createElement("b");
      b.textContent = k + ": ";
      div.append(b, document.createTextNode(v));
      return div;
    }}));
  }} catch (error) {{
    body.textContent = "Unavailable: " + error.message;
  }}
}}
refreshNeural();
setInterval(refreshNeural, 1000);
badGazeNote.addEventListener("keydown", (event) => {{ if (event.key === "Enter") sendBadGaze(); }});
let gazeControlBusy = false;
let gazeChoiceDirty = false;
let gazeRevision = 0;
let tourControlBusy = false;
let tourActive = false;
async function refreshGazeControl() {{
  const revision = gazeRevision;
  try {{
    const state = await faceData("/api/gaze-mode");
    if (revision !== gazeRevision || gazeControlBusy) return;
    offscreenAvailable = !!state.offscreen_available;
    if (!gazeChoiceDirty) {{
      gazeMode.value = state.mode;
      offscreenVoice.checked = !!state.offscreen_gate;
    }}
    offscreenVoice.disabled = !wakeTurnModes.has(gazeMode.value) || !offscreenAvailable || !!state.movement_worker?.supervised_shadow;
    gazeMode.disabled = applyGaze.disabled = false;
    const name = mode => [...gazeMode.options].find(option => option.value === mode)?.textContent || "Unknown";
    const physical = ["face", "voice", "social"].includes(state.mode);
    const reject = state.worker_rejection;
    gazeBehavior.textContent = state.gaze_behavior || "Gaze idle";
    const trial = state.movement_worker?.voice_trial_result;
    const listenReady = trial === "armed" && state.active_controller === "voice" && state.offscreen_gate
      && state.tracking_enabled && state.camera_fresh && state.motor_gate === "enabled" && !reject
      && state.head_feedback_age_s != null;
    voiceTrialStatus.textContent = listenReady ? "READY — SAY HEY REACHY"
      : ({{
          awaiting_arm: "Supervised Follow Voice awaiting ARM",
          armed: "Supervised Follow Voice held",
          seeking: "Supervised Follow Voice turning toward the caller",
          face_handoff: "Supervised Follow Voice following the matched face",
          sdk_microphone_not_ready: "Supervised Follow Voice disarmed: no fresh SDK microphone input",
        }})[trial] || (trial && trial !== "disabled" ? "Supervised Follow Voice ended: " + trial.replaceAll("_", " ") : "");
    const rejectionAction = reject?.startsWith("daemon_motors_")
      ? "Check daemon motor status, then apply the mode again"
      : ({{
          daemon_tracking_release_failed: "The worker could not release daemon tracking. Check the robot connection and reapply.",
          stale_or_invalidated_aim: "Holding until fresh matching evidence arrives",
          sdk_set_target_failed: "The SDK rejected the last motor write. Check the robot connection.",
        }})[reject] || reject;
    const reason = rejectionAction
      || (physical && !state.movement_worker?.worker_running ? "Movement worker unavailable" : null)
      || (physical && state.active_controller !== state.mode ? "Waiting for the movement worker" : null)
      || (physical && state.motor_gate !== "enabled" ? "Check daemon motor status, then apply the mode again" : null)
      || (physical && state.gesture_active ? "Gesture owns movement" : null)
      || (physical && !state.camera_fresh ? "Holding until fresh camera frames return" : null)
      || state.proposal_reason;
    gazeStatus.textContent = [
      "Selected " + name(state.mode), "Active " + name(state.active_controller),
      "Behavior " + (state.behavior_state || "unavailable"),
      state.interaction_state?.toLowerCase().replaceAll("_", " "),
      state.movement_worker?.supervised_shadow ? "Supervised launch lock" : null,
      "Daemon motors " + (state.motor_gate || "unknown"),
      "Group / speech / social gates " + [state.group_gate, state.speech_gate, state.social_gate].map(on => on ? "ON" : "OFF").join(" / "),
      state.movement_permitted ? "Gaze permitted" : "Gaze held",
      "Speaker " + (state.speaker_track_id ?? "UNKNOWN"),
      "Target " + (state.target_track_id === -2 ? "off-camera turn" : state.target_track_id ?? "—"),
      "Proposed face " + (state.proposed_track_id ?? "—"),
      state.sound_direction_deg == null ? "Sound direction unavailable"
        : "Raw sound " + state.sound_direction_deg.toFixed(1) + "° (" + state.sound_direction_status + ")",
      state.last_wake_proposal == null ? "No wake turn proposed"
        : "Last bounded wake target " + state.last_wake_proposal.bounded_yaw_deg.toFixed(1) + "° (selector accepted)",
      state.voice_orientation_reached ? "Measured head reached the voice target"
        : state.last_gaze_command ? "Worker submitted a gaze command" : "No active gaze command",
      state.sdk_head_yaw_rad == null ? "Measured yaw unavailable" : "Measured yaw " + (state.sdk_head_yaw_rad * 180 / Math.PI).toFixed(1) + "°",
      reason, state.offscreen_result, state.wake_seek_reason,
      wakeTurnModes.has(gazeMode.value) && !offscreenAvailable ? "Off-camera wake turns require speech direction and the separately approved launch gate" : null,
    ].filter(Boolean).join(" · ");
    if (state.mode !== "off" && state.tracking_enabled) {{
      document.getElementById("emergencyStopStatus").textContent = "";
    }}
  }} catch (_) {{
    if (revision === gazeRevision) {{
      voiceTrialStatus.textContent = "";
      gazeStatus.textContent = "Tracking status unavailable";
    }}
  }}
}}
gazeMode.addEventListener("change", () => {{
  gazeChoiceDirty = true;
  offscreenVoice.disabled = !wakeTurnModes.has(gazeMode.value) || !offscreenAvailable;
  if (offscreenVoice.disabled) offscreenVoice.checked = false;
}});
offscreenVoice.addEventListener("change", () => {{ gazeChoiceDirty = true; }});
applyGaze.addEventListener("click", async () => {{
  const mode = gazeMode.value;
  const revision = ++gazeRevision;
  gazeControlBusy = gazeMode.disabled = applyGaze.disabled = true;
  try {{
    if (!await ensureSession()) throw new Error("Open Face Insight locally.");
    const res = await fetch("/api/gaze-mode", {{
      method: "POST", credentials: "same-origin",
      headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ mode, offscreen: wakeTurnModes.has(mode) && offscreenVoice.checked }}),
    }});
    const result = await res.json();
    if (!res.ok || !result.ok) throw new Error(result.error || "Could not change gaze mode");
    if (revision !== gazeRevision) return;
    gazeChoiceDirty = false;
    controlStatus.textContent = "Requested: " + gazeMode.selectedOptions[0].textContent + ".";
  }} catch (error) {{
    if (revision === gazeRevision) controlStatus.textContent = error.message;
  }} finally {{
    if (revision === gazeRevision) {{
      gazeControlBusy = gazeMode.disabled = applyGaze.disabled = false;
      void refreshGazeControl();
    }}
  }}
}});
void refreshGazeControl();
setInterval(refreshGazeControl, 1000);
// Live transcript (operator request 2026-12-07): user words as they are recognised, plus Reachy's replies.
let transcriptRevision = -1;
function transcriptRow(role, text, live) {{
  const row = document.createElement("div");
  const who = document.createElement("b");
  who.textContent = role === "user" ? "You: " : "Reachy: ";
  row.append(who, document.createTextNode(text + (live ? " \u2026" : "")));
  if (role !== "user") row.style.opacity = "0.75";
  return row;
}}
async function refreshTranscript() {{
  try {{
    const res = await fetch("/transcript.json", {{ cache: "no-store" }});
    if (!res.ok) return;
    const t = await res.json();
    if (t.revision === transcriptRevision) return;
    transcriptRevision = t.revision;
    const lines = document.getElementById("transcriptLines");
    lines.replaceChildren(...t.lines.map(line => transcriptRow(line.role, line.text, false)));
    const partial = document.getElementById("transcriptPartial");
    partial.replaceChildren(...["user", "assistant"].filter(r => t.partial[r]).map(r => transcriptRow(r, t.partial[r], true)));
    const box = document.getElementById("liveTranscript");
    box.scrollTop = box.scrollHeight;
  }} catch (error) {{}}
}}
setInterval(refreshTranscript, 250);
function setTour(action) {{
  return new Promise((resolve, reject) => {{
    const protocol = location.protocol === "https:" ? "wss:" : "ws:";
    const ws = new WebSocket(protocol + "//" + location.hostname + ":7860/rpc");
    const timer = setTimeout(() => finish(new Error("Conversation control timed out")), 8000);
    function finish(error) {{
      clearTimeout(timer);
      ws.close();
      if (error) reject(error);
      else resolve();
    }}
    ws.onopen = () => ws.send(JSON.stringify({{ jsonrpc: "2.0", id: 1, method: "parcs.control", params: {{ action }} }}));
    ws.onmessage = event => {{
      const response = JSON.parse(event.data);
      if (response.id === 1) finish(response.error ? new Error(response.error.message) : null);
    }};
    ws.onerror = () => finish(new Error("Conversation controls unavailable"));
  }});
}}
tourToggle.addEventListener("click", async () => {{
  tourControlBusy = tourToggle.disabled = true;
  try {{
    await setTour(tourActive ? "stop" : "standard");
    controlStatus.textContent = tourActive ? "PARCS tour stopped." : "PARCS tour started.";
  }} catch (error) {{
    controlStatus.textContent = error.message;
  }} finally {{
    tourControlBusy = false;
  }}
}});
async function faceData(path) {{
  if (!await ensureSession()) throw new Error("Face Insight session unavailable");
  const res = await fetch(path, {{ cache: "no-store", credentials: "same-origin" }});
  if (!res.ok) throw new Error("Request failed");
  return res.json();
}}
let openProfile = null;
function hideSamples() {{
  openProfile = null;
  document.getElementById("samples").hidden = true;
}}
async function galleryPost(path, body) {{
  if (!(await ensureSession())) {{ alert("Open this page from http://127.0.0.1 to edit the gallery"); return null; }}
  const res = await fetch(path, {{
    method: "POST", headers: {{ "Content-Type": "application/json" }}, credentials: "same-origin",
    body: JSON.stringify(body),
  }});
  const data = await res.json().catch(() => ({{}}));
  if (!res.ok) {{ alert(data.error || "Gallery change failed"); return null; }}
  return data;
}}
async function showSamples(profileId) {{
  let data;
  try {{ data = await faceData("/api/people/samples?profile_id=" + encodeURIComponent(profileId)); }}
  catch (_) {{ alert("Could not load samples"); return; }}
  openProfile = profileId;
  document.getElementById("samples").hidden = false;
  document.getElementById("samplesTitle").textContent = data.display_name + " · " + data.samples.length + " samples";
  document.getElementById("forgetPerson").onclick = async () => {{
    if (!confirm("Delete " + data.display_name + " completely (face samples, voice, notes)? This cannot be undone.")) return;
    if (await galleryPost("/api/people/forget", {{ profile_id: profileId }})) {{
      setStatus("Deleted " + data.display_name);
      hideSamples();
      refreshGallery();
    }}
  }};
  document.getElementById("sampleRows").replaceChildren(...data.samples.map((sample, i) => {{
    const row = document.createElement("tr");
    const saved = sample.created_ms ? new Date(sample.created_ms).toLocaleString() : "unknown (legacy)";
    const sim = sample.similarity_to_others;
    const cells = [String(i + 1), saved, sample.source + (sample.current_model ? "" : " · old model"),
                   sim == null ? "—" : sim.toFixed(2)];
    cells.forEach((text, k) => {{
      const td = document.createElement("td");
      td.textContent = text;
      if (k === 3 && sim != null && sim < 0.45) td.className = "odd";
      row.appendChild(td);
    }});
    const td = document.createElement("td");
    const del = document.createElement("button");
    del.type = "button"; del.className = "danger"; del.textContent = "Delete";
    del.onclick = async () => {{
      if (!confirm("Delete sample " + (i + 1) + " of " + data.display_name + "?")) return;
      if (await galleryPost("/api/people/delete-sample", {{ sample_id: sample.sample_id }})) {{
        await showSamples(profileId);
        refreshGallery();
      }}
    }};
    td.appendChild(del);
    row.appendChild(td);
    return row;
  }}));
  refreshGallery();
}}
async function refreshGallery() {{
  const list = document.getElementById("gallery");
  const count = document.getElementById("galleryCount");
  try {{
    const data = await faceData("/api/people");
    const profiles = data.profiles || [];
    count.textContent = "(" + profiles.length + ")";
    list.replaceChildren(...profiles.map(profile => {{
      const row = document.createElement("li");
      row.textContent = (profile.display_name || profile.profile_id) + " · "
        + (profile.face_template_count ?? 0) + " face samples";
      row.setAttribute("aria-selected", String(profile.profile_id === openProfile));
      row.onclick = () => showSamples(profile.profile_id);
      return row;
    }}));
    if (!profiles.length) list.textContent = "No enrolled people.";
    if (openProfile != null && !profiles.some(p => p.profile_id === openProfile)) hideSamples();
  }} catch (_) {{
    list.textContent = "Gallery unavailable.";
  }}
}}
async function refreshFaceLogs() {{
  const rows = document.getElementById("faceLogRows");
  try {{
    const [identity, speaker] = await Promise.all([
      faceData("/api/identity-events"),
      faceData("/api/speaker-events"),
    ]);
    const events = [...(identity.events || []), ...(speaker.events || [])]
      .sort((a, b) => (b.mono_time ?? 0) - (a.mono_time ?? 0)).slice(0, 30);
    rows.replaceChildren(...events.map(event => {{
      const row = document.createElement("p");
      row.textContent = [event.kind, event.reason, event.track_id == null ? null : "#" + event.track_id]
        .filter(Boolean).join(" · ");
      return row;
    }}));
    if (!events.length) rows.textContent = "No face or speaker events yet.";
  }} catch (_) {{
    rows.textContent = "Face and speaker logs unavailable.";
  }}
}}
refreshGallery();
document.getElementById("refreshPeople").onclick = refreshGallery;
document.getElementById("refreshFaceLogs").onclick = refreshFaceLogs;
async function updateLearning(action, attemptId) {{
  try {{
    if (!await ensureSession()) throw new Error("Face Insight session unavailable");
    const response = await fetch("/api/av-learning", {{
      method: "POST", credentials: "same-origin", headers: {{ "Content-Type": "application/json" }},
      body: JSON.stringify({{ action, attempt_id: attemptId }}),
    }});
    const result = await response.json();
    if (!result.ok) throw new Error(result.error);
    await refreshLearning();
  }} catch (error) {{
    document.getElementById("learningStatus").textContent = error.message;
  }}
}}
async function refreshLearning() {{
  const status = document.getElementById("learningStatus");
  const rows = document.getElementById("learningRows");
  try {{
    const data = await faceData("/api/av-learning");
    rows.replaceChildren();
    document.getElementById("learningRollback").disabled = !data.enabled;
    document.getElementById("learningReset").disabled = !data.enabled;
    if (!data.enabled) {{
      status.textContent = "Learning is off. An approved launch can enable REACHY_MINI_AV_LEARNING.";
      return;
    }}
    const deg = value => value == null ? "—" : value.toFixed(1) + "°";
    const rad = value => value == null ? "—" : deg(value * 180 / Math.PI);
    status.textContent = [
      "Offset " + deg(data.model.offset_deg), "Model " + data.model.version,
      "Uncertainty (MAD) " + deg(data.model.uncertainty_mad_deg),
      "Verified updates " + data.model.verified_count,
      "Recent confirmed median error " + deg(data.recent_confirmed_median_error_deg),
      "Raw angle " + rad(data.raw_doa_rad),
      "Predicted world bearing " + rad(data.direction?.world_yaw_rad),
      "Proposed turn target " + rad(data.proposed_yaw_rad),
    ].join(" · ");
    for (const attempt of data.attempts) {{
      const row = document.createElement("p");
      row.textContent = [
        new Date(attempt.timestamp * 1000).toLocaleTimeString(), attempt.outcome.replaceAll("_", " "),
        "Measured turn " + deg(attempt.measured_turn_deg),
        "Error " + deg(attempt.angular_error_deg),
        attempt.confirmed ? (attempt.active ? "Confirmed" : "Archived") : "No model update",
      ].join(" · ");
      if (attempt.outcome === "face_candidate" && !attempt.confirmed && Math.abs(attempt.baseline_error_deg) <= 25) {{
        const button = document.createElement("button");
        button.textContent = "Confirm caller on track " + attempt.track_id;
        button.onclick = () => updateLearning("confirm", attempt.id);
        row.append(" ", button);
      }}
      rows.append(row);
    }}
  }} catch (_) {{
    status.textContent = "Learning history unavailable.";
  }}
}}
document.getElementById("learningRefresh").onclick = refreshLearning;
document.getElementById("learningRollback").onclick = () => updateLearning("rollback");
document.getElementById("learningReset").onclick = () => updateLearning("reset");
const faceViews = [...document.querySelectorAll("#faceNav [data-view]")];
for (const button of faceViews) {{
  button.addEventListener("click", () => {{
    for (const view of faceViews) {{
      const active = view === button;
      view.setAttribute("aria-pressed", String(active));
      document.getElementById(view.dataset.view).hidden = !active;
    }}
    if (button.dataset.view === "faceLogs") void refreshFaceLogs();
    if (button.dataset.view === "faceLearning") void refreshLearning();
    if (button.dataset.view === "faceGalleryPanel") void refreshGallery();
  }});
}}

document.getElementById("emergencyStop").onclick = async () => {{
  const statusEl = document.getElementById("emergencyStopStatus");
  ++gazeRevision;
  gazeControlBusy = gazeMode.disabled = applyGaze.disabled = true;
  statusEl.textContent = "stopping…";
  try {{
    const res = await fetch("/api/emergency_stop", {{ method: "POST", credentials: "same-origin" }});
    const data = await res.json().catch(() => ({{}}));
    if (res.ok && data.ok) {{
      statusEl.textContent = "STOPPED — head tracking off";
      statusEl.style.color = "#f87171";
      gazeMode.value = "off";
      gazeChoiceDirty = false;
      controlStatus.textContent = "To resume, choose a tracking mode and click Apply tracking mode.";
    }} else {{
      statusEl.textContent = "stop failed: " + (data.error || res.status);
      statusEl.style.color = "#fbbf24";
    }}
  }} catch (err) {{
    statusEl.textContent = "stop unreachable";
    statusEl.style.color = "#fbbf24";
  }} finally {{
    gazeControlBusy = gazeMode.disabled = applyGaze.disabled = false;
    void refreshGazeControl();
  }}
}};

function tuneLowLatency(session) {{
  const pc = session.rtcPeerConnection;
  if (!pc) return;
  for (const receiver of pc.getReceivers()) {{
    if (receiver.track && receiver.track.kind === "video") {{
      try {{ receiver.jitterBufferTarget = 0; }} catch (_) {{}}
      try {{ receiver.track.contentHint = "motion"; }} catch (_) {{}}
    }}
  }}
  try {{ video.latencyHint = "interactive"; }} catch (_) {{}}
}}
function downsampleTo16k(int16, inRate) {{
  if (inRate === 16000) return int16;
  const ratio = inRate / 16000;
  const outLen = Math.max(1, Math.floor(int16.length / ratio));
  const out = new Int16Array(outLen);
  for (let i = 0; i < outLen; i++) {{
    out[i] = int16[Math.min(int16.length - 1, Math.floor(i * ratio))];
  }}
  return out;
}}
function pcmRms(int16) {{
  if (!int16 || !int16.length) return 0;
  let sum = 0;
  for (let i = 0; i < int16.length; i++) {{
    const v = int16[i] / 32768;
    sum += v * v;
  }}
  return Math.sqrt(sum / int16.length);
}}
function pcmBody(int16) {{
  // Exact view bytes — never post a larger underlying ArrayBuffer.
  return int16.buffer.slice(int16.byteOffset, int16.byteOffset + int16.byteLength);
}}
async function postMicPcm(pcm, meta) {{
  if (micPostBusy) {{
    micPendingPcm = pcm;
    micPendingMeta = meta;
    return;
  }}
  micPostBusy = true;
  try {{
    const rms = pcmRms(pcm);
    micLastRms = rms;
    await fetch("/mic_pcm", {{
      method: "POST",
      headers: {{
        "Content-Type": "application/octet-stream",
        "X-Sample-Rate": "16000",
        "X-Capture-Rate": String((meta && meta.captureRate) || micCaptureRate || 0),
        "X-Pcm-Rms": rms.toFixed(5),
        "X-Audio-Source": "robot_webrtc_opus",
        "X-Audio-Track": "robot",
      }},
      body: pcmBody(pcm),
      cache: "no-store",
    }});
    micChunksOk += 1;
  }} catch (_) {{
  }} finally {{
    micPostBusy = false;
    if (micPendingPcm) {{
      const next = micPendingPcm;
      const nextMeta = micPendingMeta;
      micPendingPcm = null;
      micPendingMeta = null;
      postMicPcm(next, nextMeta);
    }}
  }}
}}
async function setupRobotMicFromTrack(track) {{
  if (!ROBOT_AUDIO || !track) return;
  // Rebuild if a new unmuted track arrives after an empty/muted first bind.
  if (audioTrack && audioTrack.id === track.id && audioWorkletNode) return;
  try {{
    stopRobotMic();
    audioTrack = track;
    try {{ track.enabled = true; }} catch (_) {{}}
    try {{ track.contentHint = "speech"; }} catch (_) {{}}
    const onTrackState = () => {{
      try {{
        setStatus(
          "H.264 + robot mic · track "
          + (track.readyState || "?")
          + (track.muted ? " muted" : " live")
          + " · RMS " + (micLastRms ? micLastRms.toFixed(3) : "—"),
          !track.muted
        );
      }} catch (_) {{}}
    }};
    try {{ track.addEventListener("mute", onTrackState); }} catch (_) {{}}
    try {{ track.addEventListener("unmute", onTrackState); }} catch (_) {{}}
    audioCtx = new (window.AudioContext || window.webkitAudioContext)();
    micCaptureRate = audioCtx.sampleRate || 48000;
    // Suspended AudioContext yields silent PCM (common until a user gesture).
    if (audioCtx.state === "suspended") {{
      try {{ await audioCtx.resume(); }} catch (_) {{}}
    }}
    const resume = () => {{ try {{ if (audioCtx && audioCtx.state === "suspended") audioCtx.resume(); }} catch (_) {{}} }};
    document.addEventListener("click", resume, {{ once: false }});
    document.addEventListener("keydown", resume, {{ once: false }});
    await audioCtx.audioWorklet.addModule("/static/audio_worklet.js");
    // Chromium receives Opus RTP but keeps totalSamplesReceived=0 (and the
    // AudioWorklet taps pure digital silence) unless a real sink pulls the
    // remote track. AudioWorklet alone does NOT count. Prime with a hidden
    // <audio> element + a zero-gain destination pull so decode starts without
    // audible laptop playback. Live proof: packetsReceived↑ with
    // totalSamplesReceived=0 → after prime, samples emit and Face Insight RMS
    // leaves 0.000.
    const micStream = new MediaStream([track]);
    robotMicPrimeEl = document.getElementById("robotMicPrime") || document.createElement("audio");
    robotMicPrimeEl.id = "robotMicPrime";
    robotMicPrimeEl.autoplay = true;
    robotMicPrimeEl.playsInline = true;
    robotMicPrimeEl.muted = true;
    robotMicPrimeEl.volume = 0;
    robotMicPrimeEl.style.cssText = "display:none;width:0;height:0;";
    robotMicPrimeEl.srcObject = micStream;
    if (!robotMicPrimeEl.parentNode) document.body.appendChild(robotMicPrimeEl);
    try {{ await robotMicPrimeEl.play(); }} catch (_) {{}}
    const src = audioCtx.createMediaStreamSource(micStream);
    // ~200 ms batches cut HTTP/main-thread load vs 100 ms posts.
    const frames = Math.max(3200, Math.round(micCaptureRate * 0.2));
    audioWorkletNode = new AudioWorkletNode(audioCtx, "pcm-tap", {{
      processorOptions: {{ frames }},
    }});
    audioWorkletNode.port.onmessage = (ev) => {{
      const raw = new Int16Array(ev.data);
      const pcm = downsampleTo16k(raw, micCaptureRate || 48000);
      // Still POST silence occasionally so HUD age/link_status stay honest;
      // backend gates digital silence out of HF VAD.
      postMicPcm(pcm, {{ captureRate: micCaptureRate }});
    }};
    src.connect(audioWorkletNode);
    micSilentGain = audioCtx.createGain();
    micSilentGain.gain.value = 0;
    audioWorkletNode.connect(micSilentGain);
    micSilentGain.connect(audioCtx.destination);
    onTrackState();
    const label = (track.label || track.id || "robot").slice(0, 48);
    setStatus("H.264 + robot mic Opus (" + label + ") — CV @5Hz · PCM→STT");
  }} catch (err) {{
    console.warn("robot mic setup failed", err);
    setStatus("H.264 live (mic bridge failed) — " + (err && err.message ? err.message : err), false);
  }}
}}
function stopRobotMic() {{
  try {{ if (audioWorkletNode) audioWorkletNode.port.onmessage = null; }} catch (_) {{}}
  try {{
    if (robotMicPrimeEl) {{
      robotMicPrimeEl.srcObject = null;
      robotMicPrimeEl.pause();
    }}
  }} catch (_) {{}}
  try {{ if (audioCtx) audioCtx.close(); }} catch (_) {{}}
  audioCtx = null;
  audioWorkletNode = null;
  micSilentGain = null;
  robotMicPrimeEl = null;
  audioTrack = null;
  micPendingPcm = null;
  micPendingMeta = null;
}}
function attachProducer(api, producer) {{
  if (session) return;
  setStatus("negotiating " + (producer.meta?.name || producer.id) + "…");
  session = api.createConsumerSessionWithOfferOptions(producer.id, {{
    offerToReceiveAudio: !!ROBOT_AUDIO,
    offerToReceiveVideo: true,
  }});
  session.addEventListener("error", (ev) => setStatus("WebRTC error: " + (ev.message || ev.type), false));
  session.addEventListener("closed", () => {{
    session = null;
    video.srcObject = null;
    stopRobotMic();
    setStatus("stream closed — reconnecting…", false);
    setTimeout(() => {{ for (const p of api.getAvailableProducers()) attachProducer(api, p); }}, 500);
  }});
  session.addEventListener("streamsChanged", () => {{
    const streams = session.streams;
    if (!streams.length) return;
    const vtracks = streams[0].getVideoTracks();
    for (const t of vtracks) {{ try {{ t.contentHint = "motion"; }} catch (_) {{}} }}
    // Keep video element video-only + muted (no local speaker loopback).
    video.srcObject = new MediaStream(vtracks);
    tuneLowLatency(session);
    video.play().catch(() => {{}});
    if (ROBOT_AUDIO) {{
      const atr = streams[0].getAudioTracks();
      if (atr && atr[0]) setupRobotMicFromTrack(atr[0]);
      else setStatus("H.264 live — robot audio track missing", false);
    }} else {{
      setStatus("H.264 live — feeding CV @ ~5 Hz (mic flag off)");
    }}
    startVisionPump();
  }});
  // Late audio track (some producers add Opus after the first video-only stream).
  try {{
    const pc = session.rtcPeerConnection;
    if (pc && ROBOT_AUDIO) {{
      pc.addEventListener("track", (ev) => {{
        if (ev.track && ev.track.kind === "audio") setupRobotMicFromTrack(ev.track);
      }});
    }}
  }} catch (_) {{}}
  session.connect();
}}
{browser_webrtc}

async function postVisionFrame() {{
  if (visionBusy || !video.videoWidth || video.readyState < 2) return;
  const now = performance.now();
  if (now - lastVisionPost < 200) return;
  visionBusy = true;
  lastVisionPost = now;
  try {{
    const w = video.videoWidth, h = video.videoHeight;
    if (grabCanvas.width !== w || grabCanvas.height !== h) {{
      grabCanvas.width = w; grabCanvas.height = h;
    }}
    grabCanvas.getContext("2d", {{ willReadFrequently: true }}).drawImage(video, 0, 0, w, h);
    const blob = await new Promise((resolve) => grabCanvas.toBlob(resolve, "image/jpeg", 0.6));
    if (!blob) return;
    const res = await fetch("/vision_frame", {{
      method: "POST",
      headers: {{ "Content-Type": "image/jpeg" }},
      body: blob,
      cache: "no-store",
    }});
    if (res.ok || res.status === 204) {{
      visionOk += 1;
      if (visionOk % 15 === 1) setStatus("H.264 live (" + w + "x" + h + ") · CV @5Hz");
    }}
  }} catch (_) {{
  }} finally {{
    visionBusy = false;
  }}
}}
let visionPumpStarted = false;
function startVisionPump() {{
  if (visionPumpStarted) return;
  visionPumpStarted = true;
  setInterval(() => {{ postVisionFrame(); }}, 200);
}}

function fitMetrics(srcW, srcH, viewW, viewH) {{
  const fit = Math.min(viewW / srcW, viewH / srcH);
  const drawW = srcW * fit, drawH = srcH * fit;
  return {{ ox: (viewW - drawW) / 2, oy: (viewH - drawH) / 2, drawW, drawH, fit }};
}}
function resizeCanvas() {{
  const r = canvas.getBoundingClientRect();
  const w = Math.max(1, Math.round(r.width)), h = Math.max(1, Math.round(r.height));
  if (canvas.width !== w || canvas.height !== h) {{ canvas.width = w; canvas.height = h; }}
}}
function drawOverlay(data) {{
  lastOverlay = data;
  resizeCanvas();
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const srcW = Number(data.width) || video.videoWidth || video.naturalWidth || 1280;
  const srcH = Number(data.height) || video.videoHeight || video.naturalHeight || 720;
  const {{ ox, oy, fit }} = fitMetrics(srcW, srcH, canvas.width, canvas.height);
  // Video is CSS-mirrored; canvas is not — flip X so boxes/dots stay on the face.
  const mxBox = (x, w) => srcW - x - w;
  const mxPt = (x) => srcW - x;
  for (const t of (data.tracks || [])) {{
    const box = t.box || [];
    if (box.length < 4) continue;
    const [x, yy, w, h] = box;
    const dx = mxBox(x, w);
    const speaking = !!t.speaking;
    const color = speaking ? "#3dd68c"
      : (t.stale ? "#55f" : (t.gaze ? "#0df" : (t.named ? "#3dd6c6" : "#6ea8fe")));
    ctx.strokeStyle = color;
    ctx.lineWidth = (speaking || t.gaze || t.id === selectedTrack) ? 3 : 2;
    ctx.strokeRect(ox + dx * fit, oy + yy * fit, w * fit, h * fit);
    // InsightFace 5-point landmarks (eyes, nose tip, mouth corners) — same as the tester.
    if (t.landmarks && t.landmarks.length) {{
      ctx.fillStyle = "#ffe08a";
      for (const pt of t.landmarks) {{
        if (!pt || pt.length < 2) continue;
        ctx.beginPath();
        ctx.arc(ox + mxPt(pt[0]) * fit, oy + pt[1] * fit, 3, 0, Math.PI * 2);
        ctx.fill();
      }}
    }}
    ctx.fillStyle = color;
    ctx.font = "13px IBM Plex Sans, system-ui, sans-serif";
    const name = t.name || "?";
    const mark = t.markers ? "[" + t.markers + "] " : "";
    const who = (name !== "?" && name !== "Unknown" ? name : ("Person " + t.id));
    const label = mark + who + (speaking ? " · speaking" : "");
    ctx.fillText(label, ox + dx * fit, Math.max(14, oy + yy * fit - 6));
  }}
  const asd = data.asd || {{}};
  const mp = data.multiparty || {{}};
  const liveDirection = mp.speech_direction;
  const liveHost = mp.parcs_host;
  const visitPhase = liveHost?.visit_phase || liveHost?.state || "off";
  document.getElementById("tourState").textContent = visitPhase.replaceAll("_", " ")
    + (liveHost?.visitor_count ? " · " + liveHost.visitor_count + " visible" : "");

  if (!tourControlBusy) {{
    tourActive = Boolean(liveHost && liveHost.state !== "off" && liveHost.state !== "stopped");
    tourToggle.textContent = liveHost?.greeting ? "Cancel invitation"
      : tourActive ? "Stop PARCS tour" : "Start PARCS tour";
    tourToggle.disabled = !liveHost;
  }}
  const formatTarget = (id, confidence) => id == null ? "UNKNOWN"
    : "#" + id + (Number.isFinite(confidence) ? " · " + confidence.toFixed(2) : "");
  document.getElementById("liveVad").textContent = data.asd?.vad_speech ? "speaking" : "quiet";
  document.getElementById("liveSpeaker").textContent = formatTarget(mp.detected_speaker_id, mp.evidence_confidence);
  document.getElementById("liveDirection").textContent = formatTarget(liveDirection?.track_id, liveDirection?.confidence);
  document.getElementById("liveAddressee").textContent = liveHost?.addressee != null
    ? "#" + liveHost.addressee : liveHost?.state === "off" || !liveHost ? "inactive" : liveHost.audience;
  const proposedSocial = mp.social_proposal?.target;
  document.getElementById("liveGaze").textContent = (proposedSocial == null ? "—" : "#" + proposedSocial)
    + (mp.social_proposal?.reason ? " · " + mp.social_proposal.reason.replaceAll("_", " ") : "")
    + (mp.group_gaze_enabled ? " · armed" : " · shadow");
  if (SDK_PREVIEW) {{
    const age = data.camera_age;
    const fresh = Number.isFinite(age) && age < 0.5;
    setStatus(fresh ? "SDK camera live" : "Waiting for fresh SDK frames", fresh);
  }}

  const social = mp.social;
  document.getElementById("socialAttention").textContent = social ? [
    social.mode + " · " + social.intent + " · " +
      (mp.social_actuation ? "adapter: " + mp.social_actuation.reason : social.motor_status),
    "Primary " + (social.primary ?? "—") + " · glance " + (social.glance ?? "—"),
    social.reason + " · dwell " + social.remaining_dwell.toFixed(1) + "s",
    ...social.people.map(p => "#" + p.track_id + " " + p.role + " · " + p.evidence),
  ].join("\\n") : "Research policy shadow is off";
  const names = (asd.active_names && asd.active_names.length)
    ? asd.active_names.join(", ")
    : "—";
  const neuralOk = !!asd.neural_asd_available;
  const backend = asd.asd_backend || (neuralOk ? "lrasd" : "doa_only");
  document.getElementById("asdState").textContent = "speaking: " + names
    + (names !== "—" ? "" : (" (" + (asd.state || "silence") + ")"));
  const neuralEl = document.getElementById("neural");
  if (neuralEl) {{
    neuralEl.textContent = neuralOk ? ("available · " + backend) : ("DoA margin · " + backend);
    neuralEl.style.color = names !== "—" ? "#3dd68c" : (neuralOk ? "#3dd68c" : "#f0a060");
  }}
  const speechRaw = asd.speech_detected_raw;
  const speechHeld = asd.speech_detected_held;
  document.getElementById("speech").textContent =
    (speechRaw == null ? "—" : String(speechRaw)) + " / " +
    (speechHeld == null ? "—" : String(speechHeld));
  const doa = asd.doa || {{}};
  const doaStatus = doa.status || (asd.doa_ok ? "LIVE" : "UNAVAILABLE");
  const doaStatusEl = document.getElementById("doaStatus");
  if (doaStatusEl) {{
    const err = doa.last_error || asd.doa_error || "";
    doaStatusEl.textContent = doaStatus + (err ? (" · " + err) : "");
    doaStatusEl.style.color = doaStatus === "LIVE" ? "#3dd68c" : (doaStatus === "STALE" ? "#f0a060" : "#e35d6a");
  }}
  const doaAnglesEl = document.getElementById("doaAngles");
  if (doaAnglesEl) {{
    const fresh = doa.fresh_angle_rad;
    const deg = doa.fresh_angle_deg;
    const bin = doa.direction_bin || "?";
    const fmtR = (v) => v == null ? "—" : (Number(v).toFixed(3) + " rad");
    const fmtD = (v) => v == null ? "—" : (Number(v).toFixed(1) + "°");
    const reflect = document.getElementById("doaReflected").checked;
    const display = fresh == null ? null : reflect ? Math.PI - Number(fresh) : Number(fresh);
    const shownBin = display == null ? "?" : display < Math.PI / 2 - 0.35 ? "LEFT"
      : display > Math.PI / 2 + 0.35 ? "RIGHT" : "CENTER";
    doaAnglesEl.textContent = fmtR(display) + " / " + fmtD(display == null ? null : display * 180 / Math.PI)
      + " / " + shownBin + (reflect ? " (provisional, raw " + fmtD(deg) + ")" : " (raw " + bin + ")")
      + (doa.speech_detected ? " · SPEAK" : " · quiet");
  }}
  const doaAgeEl = document.getElementById("doaAge");
  if (doaAgeEl) {{
    const ageMs = doa.observation_age_ms != null ? doa.observation_age_ms
      : (doa.observation_age_s != null ? Math.round(Number(doa.observation_age_s) * 1000) : null);
    const lat = doa.poll_latency_ms != null ? doa.poll_latency_ms : asd.doa_latency_ms;
    doaAgeEl.textContent =
      (ageMs == null ? "—" : (Number(ageMs) + " ms"))
      + " / "
      + (lat == null ? "—" : (Number(lat).toFixed(0) + " ms"));
  }}
  const doaCountsEl = document.getElementById("doaCounts");
  if (doaCountsEl) {{
    doaCountsEl.textContent =
      (doa.poll_success_count ?? 0) + " / "
      + (doa.poll_failure_count ?? 0) + " / "
      + (doa.poll_timeout_count ?? 0)
      + " (to=" + (doa.timeout_rate ?? 0) + ")"
      + (doa.polling ? " · polling" : " · stopped");
  }}
  const lastSp = document.getElementById("doaLastSpeech");
  if (lastSp) {{
    const hist = doa.last_speech_angle_rad;
    const histDeg = doa.last_speech_angle_deg;
    if (hist == null) lastSp.textContent = "—";
    else {{
      lastSp.textContent = Number(hist).toFixed(3) + " rad (" + Number(histDeg).toFixed(1) + "°)"
        + (doa.last_speech_is_current ? " · current" : " · historical only");
      lastSp.style.color = doa.last_speech_is_current ? "#3dd68c" : "#9aa7b8";
    }}
  }}
  const gazeEl = document.getElementById("doaGaze");
  if (gazeEl) {{
    const g = doa.proposed_gaze || {{}};
    const yw = g.proposed_world_yaw_rad != null ? g.proposed_world_yaw_rad : g.proposed_head_relative_rad;
    const yd = g.proposed_world_yaw_deg != null ? g.proposed_world_yaw_deg : g.proposed_head_relative_deg;
    if (yw == null) gazeEl.textContent = "— (" + (g.reason || "n/a") + ")";
    else gazeEl.textContent = Number(yw).toFixed(3) + " rad (" + Number(yd).toFixed(1) + "°) · " + (g.reason || "");
  }}
  const va = asd.voice_attention || {{}};
  const vaEl = document.getElementById("voiceAttn");
  if (vaEl) {{
    const ev = va.last_event;
    if (!va.enabled) vaEl.textContent = "flag off";
    else if (!ev) vaEl.textContent = "listening (dry-run)";
    else vaEl.textContent = (ev.recognized_phrase || "?") + " → " + (ev.target_kind || "?");
    const d = doa.interval_shadow || {{}};
    if (d.reason) vaEl.textContent += " · " + d.reason + " · face " + (d.candidate_track_id ?? "—")
      + " · world yaw " + (d.world_yaw_rad == null ? "—" : (d.world_yaw_rad * 180 / Math.PI).toFixed(1) + "°")
      + " · head yaw " + (d.head_relative_yaw_rad == null ? "—" : (d.head_relative_yaw_rad * 180 / Math.PI).toFixed(1) + "°")
      + " · " + (d.speech_flag_count ?? 0) + "/" + (d.sample_count ?? 0) + " flagged · shadow"
      + " · primary " + (d.social_primary ?? "—");
    const recent = (doa.history || []).slice(-6).filter(s => s.angle_rad != null);
    if (recent.length) vaEl.textContent += " · recent " + recent.map(s =>
      (s.angle_rad * 180 / Math.PI).toFixed(0) + "°" + (s.speech_detected ? "*" : "")
    ).join(", ");
  }}
  const mic = asd.robot_mic || {{}};
  const micEl = document.getElementById("robotMic");
  if (micEl) {{
    const link = mic.link_status
      || ((mic.last_chunk_age_ms != null && mic.last_chunk_age_ms > 1500)
        ? (mic.last_chunk_age_ms > 5000 ? "DISCONNECTED" : "STALE")
        : (mic.connected ? "CONNECTED" : "DISCONNECTED"));
    if (SDK_PREVIEW) {{
      micEl.textContent = "SDK audio";
      micEl.style.color = "#9aa7b8";
    }} else if (!mic.enabled && (mic.mode || ROBOT_AUDIO_MODE) === "off") {{
      micEl.textContent = "flag off";
      micEl.style.color = "#9aa7b8";
    }} else {{
      const rms = mic.rms != null ? Number(mic.rms).toFixed(3) : "—";
      const dbfs = mic.dbfs != null ? (Number(mic.dbfs).toFixed(1) + " dBFS") : "—";
      const speech = mic.speech_activity ? "SPEECH" : (mic.silent ? "SILENCE" : "—");
      micEl.textContent = link
        + (mic.muted ? " · muted" : "")
        + " · RMS " + rms + " (" + dbfs + ")"
        + " · " + speech
        + " · age " + (mic.last_chunk_age_ms == null ? "—" : (mic.last_chunk_age_ms + "ms"));
      micEl.style.color = link === "CONNECTED"
        ? (mic.muted ? "#f0a060" : "#3dd68c")
        : (link === "STALE" ? "#f0a060" : "#e35d6a");
    }}
  }}
  const wordsEl = document.getElementById("lastWords");
  if (wordsEl) {{
    const delay = va.last_event && va.last_event.transcript_lag_s != null
      ? (" · lag " + Number(va.last_event.transcript_lag_s).toFixed(2) + "s")
      : "";
    wordsEl.textContent = (va.last_transcript || (va.last_event && va.last_event.transcript) || "—") + delay;
  }}
  const wakeEl = document.getElementById("wakePhrase");
  if (wakeEl) {{
    const wp = va.last_wake_phrase || (va.last_event && va.last_event.recognized_phrase);
    wakeEl.textContent = wp || "—";
    wakeEl.style.color = wp ? "#3dd68c" : "#9aa7b8";
  }}
  const reasonEl = document.getElementById("attnReason");
  if (reasonEl) {{
    const ev = va.last_event;
    reasonEl.textContent = ev
      ? ((ev.reason || "?") + (ev.correlation_reason ? (" · " + ev.correlation_reason) : "")
         + " · motors OFF")
      : ("motors OFF" + (va.enabled ? " · listening" : ""));
  }}
  const alignEl = document.getElementById("doaAlign");
  if (alignEl) {{
    const ev = va.last_event;
    if (!ev) alignEl.textContent = "—";
    else {{
      const lag = ev.transcript_lag_s != null ? (Number(ev.transcript_lag_s).toFixed(2) + "s lag") : "lag n/a";
      const n = ev.doa_sample_count != null ? (ev.doa_sample_count + " samples") : "";
      alignEl.textContent = (ev.correlation_reason || "?") + " · " + lag + (n ? (" · " + n) : "");
    }}
  }}
  const cons = document.getElementById("doaConsole");
  if (cons) {{
    const fresh = doa.fresh_angle_rad;
    const deg = doa.fresh_angle_deg;
    const ageMs = doa.observation_age_ms != null ? doa.observation_age_ms : "—";
    const ev = va.last_event;
    const link = mic.link_status || (mic.connected ? "CONNECTED" : "DISCONNECTED");
    const micLine = (!mic.enabled && (mic.mode || "off") === "off")
      ? "Mic: flag off (DoA still LIVE via USB)"
      : ("Mic: " + link + " robot WebRTC Opus"
         + (mic.muted ? " (muted while speaking)" : "")
         + (mic.rms != null ? (" · RMS " + Number(mic.rms).toFixed(3)) : ""));
    if (doa.speech_detected && doaStatus === "LIVE" && fresh != null) {{
      cons.textContent =
        "SPEECH DETECTED\\n"
        + "DoA: " + Number(fresh).toFixed(3) + " rad\\n"
        + "Angle: " + Number(deg).toFixed(1) + "°\\n"
        + "Direction: " + (doa.direction_bin || "?") + "\\n"
        + "Age: " + ageMs + " ms\\n"
        + "Conf: n/a (daemon field absent)\\n"
        + micLine + "\\n"
        + "Words: " + (va.last_transcript || "—") + "\\n"
        + "Wake: " + (va.last_wake_phrase || (ev && ev.recognized_phrase) || "—") + "\\n"
        + "Target: " + (ev ? (ev.target_kind + " · " + ev.reason) : "—") + "\\n"
        + "Source: " + (doa.source_label || "Robot microphone array");
      cons.style.color = "#3dd68c";
    }} else {{
      const hist = doa.last_speech_angle_rad;
      cons.textContent =
        (doaStatus === "LIVE" ? "QUIET" : doaStatus) + "\\n"
        + "Fresh DoA: " + (fresh == null ? "—" : (Number(fresh).toFixed(3) + " rad")) + "\\n"
        + "Last speech (historical): "
        + (hist == null ? "—" : (Number(hist).toFixed(3) + " rad / " + Number(doa.last_speech_angle_deg).toFixed(1) + "°")) + "\\n"
        + "Age: " + ageMs + " ms · conf: n/a (daemon field absent)\\n"
        + micLine + "\\n"
        + "Words: " + (va.last_transcript || "—") + "\\n"
        + "Wake: " + (va.last_wake_phrase || "—") + "\\n"
        + "Source: " + (doa.source_label || "Robot microphone array");
      cons.style.color = "#9aa7b8";
    }}
  }}
  const compass = document.getElementById("doaCompass");
  if (compass) {{
    const cctx = compass.getContext("2d");
    const W = compass.width, H = compass.height;
    cctx.clearRect(0, 0, W, H);
    const cx = W / 2, cy = H - 18, R = Math.min(W, H) * 0.55;
    cctx.strokeStyle = "#334155"; cctx.lineWidth = 2;
    cctx.beginPath(); cctx.arc(cx, cy, R, Math.PI, 0); cctx.stroke();
    cctx.fillStyle = "#9aa7b8"; cctx.font = "11px sans-serif";
    cctx.fillText("LEFT 0°", 8, cy - 4);
    cctx.fillText("FRONT 90°", cx - 28, cy - R - 6);
    cctx.fillText("RIGHT 180°", W - 70, cy - 4);
    const drawNeedle = (rad, color, historical) => {{
      if (rad == null || !Number.isFinite(Number(rad))) return;
      // SDK: 0=left … π=right on upper semicircle → screen angle from +X.
      const t = Math.PI - Number(rad);
      const x = cx + Math.cos(t) * (R - 8);
      const y = cy - Math.sin(t) * (R - 8);
      cctx.strokeStyle = color; cctx.fillStyle = color; cctx.lineWidth = historical ? 2 : 3;
      cctx.beginPath(); cctx.moveTo(cx, cy); cctx.lineTo(x, y); cctx.stroke();
      cctx.beginPath(); cctx.arc(x, y, historical ? 3 : 5, 0, Math.PI * 2); cctx.fill();
    }};
    // Physical tests suggest reflection; preserve the original measurement separately.
    const reflect = document.getElementById("doaReflected").checked;
    const displayed = rad => rad == null ? null : reflect ? Math.PI - Number(rad) : rad;
    // Historical last-speech (dim) then current live speech (bright).
    if (!doa.last_speech_is_current) drawNeedle(displayed(doa.last_speech_angle_rad), "#4b5563", true);
    if (doaStatus === "LIVE" && doa.speech_detected) drawNeedle(displayed(doa.fresh_angle_rad), "#3dd68c", false);
    else if (doaStatus === "LIVE" && doa.fresh_angle_rad != null) drawNeedle(displayed(doa.fresh_angle_rad), "#f0a060", false);
    cctx.fillStyle = "#e8eef7"; cctx.beginPath(); cctx.arc(cx, cy, 4, 0, Math.PI * 2); cctx.fill();
  }}
  const cal = asd.doa_calibrated_rad;
  document.getElementById("doacal").textContent = cal == null
    ? "—"
    : (Number(cal).toFixed(3) + " rad (" + (Number(cal) * 180 / Math.PI).toFixed(1) + "°)");
  document.getElementById("asd").textContent = asd.state || "—";
  document.getElementById("backend").textContent = data.face_backend || "—";
  document.getElementById("source").textContent = data.source || "—";
  document.getElementById("age").textContent = (data.camera_age != null ? Number(data.camera_age).toFixed(2) + " s" : "—");
  document.getElementById("fid").textContent = String(data.frame_id ?? "—");
  const mpMode = document.getElementById("mpMode");
  if (mpMode) {{
    const on = !!mp.enabled;
    const applied = !!mp.applied;
    mpMode.textContent = on ? (applied ? "ON (applied)" : "ON") : "dry-run (flag off)";
    const actual = mp.actual_gaze_track_id != null ? mp.actual_gaze_track_id : mp.baseline_preferred;
    const proposed = mp.proposed_gaze_track_id != null ? mp.proposed_gaze_track_id : mp.gaze_track_id;
    document.getElementById("mpActual").textContent =
      (actual == null ? "—" : ("#" + actual)) + " / " + (proposed == null ? "—" : ("#" + proposed));
    const direction = mp.speech_direction;
    document.getElementById("mpWhy").textContent = (mp.reason || "—") + (direction
      ? " · " + direction.reason + " · " + direction.evidence + " · face " + (direction.track_id ?? "—")
      : "");
    const src = mp.speaker_source || "none";
    document.getElementById("mpSpkSrc").textContent = src === "doa_uncertain" ? "doa_uncertain (not confirmed)" : src;
    const peopleBox = document.getElementById("mpPeople");
    const rows = mp.per_person || [];
    if (!rows.length) {{
      peopleBox.textContent = "No visible people";
      peopleBox.className = "muted";
    }} else {{
      peopleBox.className = "";
      peopleBox.innerHTML = rows.map((p) => {{
        const bits = [];
        if (p.is_gaze_target) bits.push("proposed");
        if (actual != null && p.track_id === actual) bits.push("actual");
        if (p.is_addressee) bits.push("addr");
        if (p.is_speaker_claim) bits.push(p.speaker_source === "voice" || p.speaker_source === "verified" ? "spk" : "doa?");
        return '<div class="row">#' + p.track_id + " " + (p.identity || "unknown")
          + (bits.length ? (" [" + bits.join(",") + "]") : "") + "</div>";
      }}).join("");
    }}
    const evBox = document.getElementById("mpEvents");
    const events = mp.events || [];
    if (!events.length) {{
      evBox.textContent = "No proposed-attention events yet";
    }} else {{
      evBox.textContent = events.slice().reverse().slice(0, 8).map((e) => {{
        const when = e.wall_time ? new Date(e.wall_time * 1000).toLocaleTimeString() : "?";
        return when
          + " prop=" + (e.proposed_gaze_track_id ?? "—")
          + " act=" + (e.actual_gaze_track_id ?? "—")
          + " why=" + (e.reason || "")
          + " src=" + (e.evidence_source || "?");
      }}).join("\\n");
    }}
  }}
  const box = document.getElementById("tracks");
  box.innerHTML = "";
  for (const t of data.tracks || []) {{
    const el = document.createElement("div");
    el.className = "track"
      + (t.id === selectedTrack ? " selected" : "")
      + (t.speaking ? " speaking" : "");
    const who = t.name || "Unknown";
    el.textContent = "#" + t.id + " " + who
      + (t.markers ? " [" + t.markers + "]" : "")
      + (t.speaking ? " · speaking" : "");
    el.onclick = () => {{ selectedTrack = t.id; drawOverlay(lastOverlay || data); }};
    box.appendChild(el);
  }}
}}
canvas.addEventListener("click", (ev) => {{
  if (!lastOverlay) return;
  const srcW = Number(lastOverlay.width) || video.videoWidth || video.naturalWidth || 1280;
  const srcH = Number(lastOverlay.height) || video.videoHeight || video.naturalHeight || 720;
  const {{ ox, oy, fit }} = fitMetrics(srcW, srcH, canvas.width, canvas.height);
  const mx = srcW - (ev.offsetX - ox) / fit;
  const my = (ev.offsetY - oy) / fit;
  let hit = null;
  for (const t of lastOverlay.tracks || []) {{
    const box = t.box || [];
    if (box.length < 4) continue;
    const [x,y,w,h] = box;
    if (mx >= x && mx <= x+w && my >= y && my <= y+h) hit = t.id;
  }}
  if (hit != null) {{ selectedTrack = hit; drawOverlay(lastOverlay); }}
}});
async function pollOverlay() {{
  try {{
    const res = await fetch("/overlay.json", {{ cache: "no-store" }});
    if (res.ok) drawOverlay(await res.json());
  }} catch (_) {{}}
  setTimeout(pollOverlay, 100);
}}
window.addEventListener("resize", resizeCanvas);
pollOverlay();

document.getElementById("enroll").onclick = async () => {{
  if (selectedTrack == null) {{ alert("Click a face/track first"); return; }}
  const name = document.getElementById("name").value.trim();
  if (!name) {{ alert("Enter a name"); return; }}
  if (!(await ensureSession())) {{
    alert("Open this page from http://127.0.0.1 (the address in the app log) to enroll");
    return;
  }}
  const res = await fetch("/api/enroll", {{
    method: "POST",
    headers: {{ "Content-Type": "application/json" }},
    credentials: "same-origin",
    body: JSON.stringify({{ track_id: selectedTrack, name }}),
  }});
  const body = await res.json().catch(() => ({{}}));
  if (!res.ok) {{ alert(body.error || "enroll failed"); return; }}
  setStatus("Enrolled " + name + " from track #" + selectedTrack);
  refreshGallery();
}};
</script>
</body></html>
""".encode("utf-8")

    def _write_mjpeg(self, handler: BaseHTTPRequestHandler, *, annotated: bool) -> None:
        boundary = b"reachyframe"
        handler.send_response(200)
        handler.send_header("Age", "0")
        handler.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
        handler.send_header("Pragma", "no-cache")
        handler.send_header("Content-Type", f"multipart/x-mixed-replace; boundary={boundary.decode()}")
        handler.end_headers()
        last_frame_id = -1
        while True:
            with self._lock:
                frame_id = self._frame_id
                has_image = self._image is not None
            if not has_image:
                time.sleep(0.05)
                continue
            if frame_id == last_frame_id:
                time.sleep(0.01)
                continue
            jpeg = self._encode_latest(annotated=annotated)
            if not jpeg:
                time.sleep(0.05)
                continue
            last_frame_id = frame_id
            try:
                handler.wfile.write(b"--" + boundary + b"\r\n")
                handler.wfile.write(b"Content-Type: image/jpeg\r\n")
                handler.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode("ascii"))
                handler.wfile.write(jpeg)
                handler.wfile.write(b"\r\n")
                handler.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                return
            time.sleep(0.03)

    def start(self) -> None:
        """Start the localhost dashboard and its shared DoA subscription."""
        if self._server is not None:
            return
        preview = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                try:
                    path = self.path.split("?", 1)[0]
                    # Must run before DashboardRouter (which claims all /api/*).
                    if path == "/api/emergency_stop":
                        # User-triggered: cancel voice aim + disable face-follow.
                        # Independent of the coding agent — click STOP on Face Insight.
                        hook = preview._motion_stop_hook
                        payload = {"ok": False, "error": "stop_hook_unavailable"}
                        if callable(hook):
                            try:
                                payload = dict(hook())
                            except Exception as exc:
                                payload = {"ok": False, "error": str(exc)}
                        body = json.dumps(payload).encode("utf-8")
                        self.send_response(200 if payload.get("ok") else 500)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if path == "/api/gaze-feedback":
                        # Operator "Bad gaze" + note: a labelled moment in the behaviour-cloning log (logging only).
                        from reachy_mini_conversation_app import policy_log

                        length = int(self.headers.get("Content-Length", "0") or 0)
                        raw = self.rfile.read(min(max(length, 0), 8_000)) if length > 0 else b""
                        try:
                            data = json.loads(raw.decode("utf-8") or "{}") or {}
                            note = str(data.get("note", ""))
                            desired = str(data.get("desired", "") or "")
                        except (ValueError, AttributeError):
                            note, desired = "", ""
                        payload = policy_log.feedback(note, desired=desired)
                        body = json.dumps(payload).encode("utf-8")
                        self.send_response(200 if payload.get("ok") else 409)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if preview._dashboard.handles(path):
                        preview._dashboard.handle(self)
                        return
                    if path == "/mic_pcm":
                        # Independent of /vision_frame — never blocks CV.
                        from reachy_mini_conversation_app.audio.browser_robot_audio import (
                            get_browser_audio_slot,
                            browser_robot_audio_enabled,
                        )

                        if not browser_robot_audio_enabled():
                            self.send_error(403, "REACHY_MINI_ROBOT_AUDIO is off")
                            return
                        length = int(self.headers.get("Content-Length", "0") or 0)
                        raw = self.rfile.read(min(max(length, 0), 64_000)) if length > 0 else b""
                        try:
                            rate = int(float(self.headers.get("X-Sample-Rate", "16000") or 16000))
                        except (TypeError, ValueError):
                            rate = 16000
                        source = (self.headers.get("X-Audio-Source") or "robot_webrtc_opus").strip()
                        if source and "laptop" in source.lower():
                            # Explicit laptop mic is not a substitute for robot mic.
                            self.send_error(400, "laptop microphone not accepted as robot mic")
                            return
                        try:
                            capture_rate = int(float(self.headers.get("X-Capture-Rate", "0") or 0))
                        except (TypeError, ValueError):
                            capture_rate = 0
                        try:
                            reported_rms = float(self.headers.get("X-Pcm-Rms", "nan"))
                        except (TypeError, ValueError):
                            reported_rms = float("nan")
                        slot = get_browser_audio_slot()
                        ok = slot.push_int16(
                            raw,
                            sample_rate=rate,
                            capture_rate=capture_rate or None,
                            reported_rms=None if reported_rms != reported_rms else reported_rms,
                        )
                        if ok:
                            slot.set_connected(True, source="robot_webrtc_opus_browser")
                        self.send_response(204 if ok else 400)
                        self.end_headers()
                        return
                    if path != "/vision_frame":
                        self.send_error(404)
                        return
                    if preview._preview_mode != "h264":
                        self.send_error(409, "SDK capture owns the camera")
                        return
                    length = int(self.headers.get("Content-Length", "0") or 0)
                    raw = self.rfile.read(min(max(length, 0), 2_500_000)) if length > 0 else b""
                    if raw and preview._on_vision_frame is not None:
                        arr = np.frombuffer(raw, dtype=np.uint8)
                        image = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                        if image is not None:
                            preview._on_vision_frame(cast("NDArray[np.uint8]", image))
                    self.send_response(204)
                    self.end_headers()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return
                except Exception:
                    try:
                        self.send_error(500)
                    except Exception:
                        return

            def do_GET(self) -> None:
                try:
                    path = self.path.split("?", 1)[0]
                    if path == "/api/neural-attention":
                        # Read-only: policy mode plus the separate shadow process's latest predictions.
                        from reachy_mini_conversation_app.attention import policy_mode

                        payload = json.dumps(policy_mode.neural_status()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    if path == "/dashboard":
                        self.send_response(302)
                        self.send_header("Location", "/")
                        self.send_header("Content-Length", "0")
                        self.end_headers()
                        return
                    if preview._dashboard.handles(path):
                        preview._dashboard.handle(self)
                        return
                    if path == "/transcript.json":
                        from reachy_mini_conversation_app import live_transcript

                        payload = json.dumps(live_transcript.snapshot()).encode()
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    if path == "/overlay.json":
                        with preview._lock:
                            payload = preview._overlay_json
                        self.send_response(200)
                        self.send_header("Content-Type", "application/json")
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    if path in {"/attention_dryrun.json", "/attention_dryrun.jsonl"}:
                        log = preview._multiparty_dryrun_log
                        if log is None:
                            self.send_error(503, "dry-run log not attached")
                            return
                        if path.endswith(".jsonl"):
                            lines = [json.dumps(event, separators=(",", ":")) for event in log.recent(log.max_events)]
                            body = ("\n".join(lines) + ("\n" if lines else "")).encode("utf-8")
                            ctype = "application/x-ndjson"
                        else:
                            body = json.dumps(log.export_json(), indent=2).encode("utf-8")
                            ctype = "application/json"
                        self.send_response(200)
                        self.send_header("Content-Type", ctype)
                        self.send_header("Cache-Control", "no-store")
                        self.send_header("Access-Control-Allow-Origin", "*")
                        self.send_header("Content-Length", str(len(body)))
                        self.end_headers()
                        self.wfile.write(body)
                        return
                    if path in ("/raw.jpg", "/raw.jpeg"):
                        payload = preview._encode_latest(annotated=False)
                        if not payload:
                            self.send_error(503)
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    if path in ("/annotated.jpg", "/annotated.jpeg", "/frame.jpg"):
                        payload = preview._encode_latest(annotated=True)
                        if not payload:
                            self.send_error(503)
                            return
                        self.send_response(200)
                        self.send_header("Content-Type", "image/jpeg")
                        self.send_header("Cache-Control", "no-store, no-cache, must-revalidate, max-age=0")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    if path == "/raw.mjpg":
                        preview._write_mjpeg(self, annotated=False)
                        return
                    if path in ("/annotated.mjpg", "/stream.mjpg"):
                        preview._write_mjpeg(self, annotated=True)
                        return
                    if path in (
                        "/static/gstwebrtc-api.esm.js",
                        "/static/audio_worklet.js",
                    ):
                        name = path.rsplit("/", 1)[-1]
                        script = _PREVIEW_STATIC / name
                        if not script.is_file():
                            self.send_error(404)
                            return
                        payload = script.read_bytes()
                        self.send_response(200)
                        self.send_header("Content-Type", "text/javascript; charset=utf-8")
                        self.send_header("Cache-Control", "public, max-age=86400")
                        self.send_header("Content-Length", str(len(payload)))
                        self.end_headers()
                        self.wfile.write(payload)
                        return
                    page = preview._page_html()
                    self.send_response(200)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(page)
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    return

            def log_message(self, format: str, *args: object) -> None:
                return

            def handle_one_request(self) -> None:
                try:
                    super().handle_one_request()
                except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                    pass

        class PreviewServer(ThreadingHTTPServer):
            def handle_error(self, request: Any, client_address: Any) -> None:
                exc = sys.exc_info()[1]
                if isinstance(exc, (BrokenPipeError, ConnectionResetError, ConnectionAbortedError)):
                    return
                super().handle_error(request, client_address)

        # 8765 first; if another program holds it (2026-12-07: an unrelated local server), use the next free port.
        for port in range(8765, 8771):
            try:
                self._server = PreviewServer(("127.0.0.1", port), Handler)
                break
            except OSError:
                if port == 8770:
                    raise
                logger.warning("Face preview port %d is in use; trying %d", port, port + 1)
        threading.Thread(
            target=cast(ThreadingHTTPServer, self._server).serve_forever, name="face-preview", daemon=True
        ).start()
        self._doa_hint.start()
        logger.info(
            f"Face preview at http://127.0.0.1:{port} — %s display; CV from %s (%s); "
            "Face Insight with DoA speaking overlay",
            "H.264" if self._preview_mode == "h264" else "MJPEG",
            ("browser-grabbed H.264 frames" if self._preview_mode == "h264" else "SDK get_frame"),
            self._camera_host,
        )

    def stop(self) -> None:
        """Stop preview requests and release the shared direction subscription."""
        server, self._server = self._server, None
        if server is not None:
            server.shutdown()
            server.server_close()
        self._doa_hint.stop()
