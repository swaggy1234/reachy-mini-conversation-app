#!/usr/bin/env python3
"""Active Speaker Detection experiment (DoA debug + optional live LR-ASD).

Modes
  bridge   Reuse production :8765 overlay/raw.jpg + daemon DoA (default).
  live-av  This tab is the *sole* robot WebRTC consumer (close :8765 first).
           Browser extracts audio (AudioWorklet) + video (rVFC) for LR-ASD.

Never moves motors. Does not modify production code.
"""

from __future__ import annotations
import json
import time
import argparse
import threading
from typing import Any
from pathlib import Path
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from urllib.parse import urlparse

import cv2
import numpy as np
from bridge import DoAClient, ProductionVisionBridge
from asd_lrasd import try_create_lrasd
from attribution import SpeakerAttributionManager
from calibration import Calibration
from diagnostics import read_pose, pose_diagnostics, shadow_attribution
from mouth_motion import MouthMotionTracker


ROOT = Path(__file__).resolve().parent
STATIC = ROOT / "static"


def _build_face_detector():
    """Return ``frame_bgr -> list[(x,y,w,h)]`` (OpenCV 5 has no CascadeClassifier)."""

    def _via_yolo(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
        try:
            import sys

            src = ROOT.parents[1] / "reachy_mini_conversation_app" / "src"
            if str(src) not in sys.path:
                sys.path.insert(0, str(src))
            from reachy_mini_conversation_app.face_yolo import detect_face_boxes_yolo

            out = []
            for x, y, w, h, _conf in detect_face_boxes_yolo(frame):
                out.append((int(x), int(y), int(w), int(h)))
            return sorted(out, key=lambda b: b[0])
        except Exception:
            return []

    if hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
        try:
            cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

            def _haar(frame: np.ndarray) -> list[tuple[int, int, int, int]]:
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                dets = cascade.detectMultiScale(gray, 1.1, 4, minSize=(50, 50))
                return sorted([(int(a), int(b), int(c), int(d)) for a, b, c, d in dets], key=lambda t: t[0])

            # Smoke-test the cascade loads.
            _haar(np.zeros((120, 160, 3), dtype=np.uint8))
            return _haar
        except Exception:
            pass
    return _via_yolo


class ASDExperiment:
    """Run the DoA/face speaker-attribution loop and hold its latest state."""

    def __init__(
        self,
        *,
        host: str,
        production_url: str,
        mode: str,
        enable_lrasd: bool,
        calibration: Calibration | None = None,
    ) -> None:
        """Set up the DoA client, vision bridge, attribution, mouth tracking and optional LR-ASD."""
        self.host = host
        self.mode = mode
        self.doa = DoAClient(f"http://{host}:8000/api/state/doa")
        self.vision = ProductionVisionBridge(production_url)
        self._local_vision_clock = urlparse(production_url).hostname in {"127.0.0.1", "localhost", "::1"}
        self.calibration = calibration or Calibration()
        self.attr = SpeakerAttributionManager(calibration=self.calibration)
        self.mouth = MouthMotionTracker()
        self.lrasd = try_create_lrasd() if enable_lrasd else None
        self._lock = threading.Lock()
        self._latest: dict[str, Any] = {"ok": False, "message": "warming up"}
        self._jpeg = b""
        self._stop = threading.Event()
        # live-av ingest
        self._live_frame: np.ndarray | None = None
        self._live_tracks: list[dict[str, Any]] = []
        self._live_frame_id = 0
        self._av_posts = 0
        self._audio_posts = 0
        self._detect_faces = _build_face_detector()

    def start(self) -> None:
        """Start the background attribution loop thread."""
        threading.Thread(target=self._loop, name="asd-loop", daemon=True).start()

    def stop(self) -> None:
        """Signal the background loop to stop."""
        self._stop.set()

    def snapshot(self) -> dict[str, Any]:
        """Return a copy of the latest state."""
        with self._lock:
            return dict(self._latest)

    def jpeg(self) -> bytes:
        """Return the latest annotated JPEG frame."""
        with self._lock:
            return self._jpeg

    def ingest_audio_pcm16(self, pcm: bytes) -> None:
        """Push 16-bit PCM audio into LR-ASD, if it is loaded."""
        if self.lrasd is None or not pcm:
            return
        arr = np.frombuffer(pcm, dtype=np.int16).copy()
        self.lrasd.push_audio(arr)
        with self._lock:
            self._audio_posts += 1

    def ingest_jpeg(self, data: bytes) -> None:
        """Decode a posted frame, detect faces and feed them to LR-ASD and mouth tracking."""
        arr = np.frombuffer(data, dtype=np.uint8)
        frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if frame is None:
            return
        dets = self._detect_faces(frame)
        tracks = []
        for i, (x, y, w, h) in enumerate(dets[:4], start=1):
            box = [int(x), int(y), int(w), int(h)]
            tracks.append({"id": i, "name": f"Face{i}", "box": box})
            if self.lrasd is not None:
                self.lrasd.push_face(i, frame, box)
            self.mouth.update(i, frame, box)
        with self._lock:
            self._live_frame = frame
            self._live_tracks = tracks
            self._live_frame_id += 1
            self._av_posts += 1

    def _loop(self) -> None:
        while not self._stop.is_set():
            t_loop = time.perf_counter()
            doa = self.doa.sample()
            measured_pose = read_pose(self.host)
            overlay = {}

            if self.mode == "live-av":
                with self._lock:
                    frame = None if self._live_frame is None else self._live_frame.copy()
                    tracks = list(self._live_tracks)
                    frame_id = self._live_frame_id
                    width = int(frame.shape[1]) if frame is not None else 1280
                    height = int(frame.shape[0]) if frame is not None else 720
                vision_ok = frame is not None
                vision_ms = 0.0
                vision_err = None if vision_ok else "waiting_for_browser_av"
                source = "live_webrtc_browser"
                face_backend = "haar_live"
            else:
                vision = self.vision.sample()
                overlay = vision.overlay or {}
                frame = vision.frame_bgr
                tracks = list((vision.overlay or {}).get("tracks") or [])
                width = int((vision.overlay or {}).get("width") or 1280)
                height = int((vision.overlay or {}).get("height") or 720)
                frame_id = (vision.overlay or {}).get("frame_id")
                vision_ok = vision.ok
                vision_ms = vision.latency_ms
                vision_err = vision.error
                source = (vision.overlay or {}).get("source")
                face_backend = (vision.overlay or {}).get("face_backend")
                if frame is not None:
                    for tr in tracks:
                        box = tr.get("box") or []
                        if not box:
                            continue
                        tid = int(tr["id"])
                        if self.lrasd is not None:
                            self.lrasd.push_face(tid, frame, list(box))
                        self.mouth.update(tid, frame, list(box))

            asd_scores: dict[int, float] = {}
            asd_ms = 0.0
            with self._lock:
                av_posts = self._av_posts
                audio_posts = self._audio_posts
            neural_block = ""
            if self.lrasd is None:
                neural_block = "lrasd_not_loaded"
            elif self.mode != "live-av":
                neural_block = (
                    "bridge_mode_no_robot_pcm — close :8765 and use --mode live-av --lrasd "
                    "for neural ASD (5Hz JPEG alone is not enough)"
                )
            elif audio_posts < 5 or av_posts < 8:
                neural_block = f"waiting_synced_av audio_posts={audio_posts} video_posts={av_posts}"

            if self.lrasd is not None and self.mode == "live-av":
                asd_scores, asd_ms = self.lrasd.scores()

            mouth_m, mouth_a = self.mouth.scores()
            neural_ready = bool(asd_scores) and self.mode == "live-av"
            backend = "lrasd+mouth+doa" if neural_ready else ("neural_asd_unavailable" if neural_block else "warming")

            result = self.attr.attribute(
                tracks=tracks,
                width=width,
                height=height,
                doa_angle=doa.angle_rad,
                speech_detected=bool(doa.speech_detected),
                lrasd_scores=asd_scores or None,
                mouth_motion=mouth_m,
                mouth_aspect=mouth_a,
                asd_backend=backend,
                neural_ready=neural_ready,
                neural_block_reason=neural_block,
                camera_mirrored=False,
            )

            annotated = None if frame is None else frame.copy()
            if annotated is not None:
                h, w = annotated.shape[:2]
                mid_y = h - 40
                cv2.line(annotated, (0, mid_y), (w, mid_y), (40, 40, 40), 10)
                if result.doa_calibrated_rad is not None:
                    dx = int((result.doa_calibrated_rad / np.pi) * (w - 1))
                    cv2.line(annotated, (dx, mid_y - 18), (dx, mid_y + 18), (0, 255, 255), 2)
                for t in result.tracks:
                    x, y, bw, bh = t.box
                    speaking = t.role == "speaking"
                    # Never paint green from DoA-only multi-face guesses.
                    color = (0, 220, 0) if speaking else (80, 80, 200)
                    cv2.rectangle(annotated, (x, y), (x + bw, y + bh), color, 3 if speaking else 2)
                    lr = "—" if t.lrasd_score is None else f"{t.lrasd_score:.2f}"
                    mm = "—" if t.mouth_motion is None else f"{t.mouth_motion:.2f}"
                    label = f"#{t.track_id} {t.name} lr={lr} m={mm} {t.role}"
                    cv2.putText(
                        annotated,
                        label,
                        (x, max(18, y - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.45,
                        color,
                        1,
                        cv2.LINE_AA,
                    )
                    if t.face_bearing_rad is not None:
                        fx = int((t.face_bearing_rad / np.pi) * (w - 1))
                        cv2.circle(annotated, (fx, mid_y), 6, color, -1)
                if not result.neural_asd_available:
                    cv2.putText(
                        annotated,
                        "NEURAL ASD UNAVAILABLE — no green from DoA alone",
                        (12, 28),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 180, 255),
                        2,
                        cv2.LINE_AA,
                    )

            jpeg = b""
            if annotated is not None:
                ok, buf = cv2.imencode(".jpg", annotated, [int(cv2.IMWRITE_JPEG_QUALITY), 78])
                if ok:
                    jpeg = buf.tobytes()

            stamp = time.monotonic()
            doa_age = None if doa.received_mono is None else stamp - doa.received_mono
            transport_stale = doa_age is None or doa_age > 0.65
            pose = pose_diagnostics(
                measured_pose, None if transport_stale else result.doa_calibrated_rad, doa.received_mono
            )
            fresh_ids = {track.get("id") for track in tracks if not track.get("stale")}
            candidate = shadow_attribution(
                overlay,
                [track for track in result.tracks if track.track_id in fresh_ids],
                self.calibration,
                stamp,
                same_clock=self._local_vision_clock,
            )
            payload = {
                "calibration": self.calibration.status(),
                "pose": pose,
                "speaker_proposal": candidate,
                "timing": {
                    "published_mono": stamp,
                    "doa_received_mono": doa.received_mono,
                    "doa_receipt_age_s": doa_age,
                    "doa_transport_stale": transport_stale,
                    "firmware_sample_age_s": None,
                },
                "ok": vision_ok and doa.ok,
                "mode": self.mode,
                "state": result.state.value,
                "reason": result.reason,
                "doa_angle_rad": result.doa_angle_rad,
                "doa_angle_deg": None if result.doa_angle_rad is None else float(result.doa_angle_rad) * 180.0 / np.pi,
                "doa_calibrated_rad": result.doa_calibrated_rad,
                "doa_calibrated_deg": None
                if result.doa_calibrated_rad is None
                else float(result.doa_calibrated_rad) * 180.0 / np.pi,
                "doa_offset_rad": result.doa_offset_rad,
                "doa_offset_deg": float(result.doa_offset_rad) * 180.0 / np.pi,
                "speech_detected_raw": result.speech_detected_raw,
                "speech_detected_held": result.speech_detected_held,
                "active_ids": result.active_ids,
                "tracks": [
                    {
                        "id": t.track_id,
                        "name": t.name,
                        "box": t.box,
                        "face_bearing_rad": t.face_bearing_rad,
                        "face_bearing_deg": None if t.face_bearing_rad is None else t.face_bearing_rad * 180.0 / np.pi,
                        "angular_error_rad": t.doa_error_rad,
                        "angular_error_deg": None if t.doa_error_rad is None else t.doa_error_rad * 180.0 / np.pi,
                        "doa_score": t.doa_score,
                        "asd_score": t.lrasd_score,
                        "mouth_motion": t.mouth_motion,
                        "mouth_aspect": t.mouth_aspect,
                        "combined": t.combined,
                        "speaking": t.role == "speaking",
                        "role": t.role,
                        "decide_note": t.reason,
                    }
                    for t in result.tracks
                ],
                "asd_backend": result.backend,
                "neural_asd_available": result.neural_asd_available,
                "neural_asd_reason": result.neural_asd_reason,
                "lrasd_loaded": self.lrasd is not None,
                "av_posts": av_posts,
                "audio_posts": audio_posts,
                "latencies_ms": {
                    "doa": doa.latency_ms,
                    "vision": vision_ms,
                    "asd": asd_ms,
                    "attr": result.latency_ms,
                    "loop": (time.perf_counter() - t_loop) * 1000.0,
                },
                "errors": {"doa": doa.error, "vision": vision_err},
                "source": source,
                "face_backend": face_backend,
                "frame_id": frame_id,
                "debug": result.debug,
                "ts": time.time(),
            }
            with self._lock:
                self._latest = payload
                if jpeg:
                    self._jpeg = jpeg
            time.sleep(0.08 if self.mode == "live-av" else 0.12)


PAGE_CSS = """
:root{--bg:#0b1220;--panel:#121a2a;--fg:#e8eef8;--muted:#8b9bb4;--ok:#3ddc97;--bad:#f88;--accent:#6ea8fe}
*{box-sizing:border-box}body{margin:0;font-family:ui-sans-serif,system-ui;background:var(--bg);color:var(--fg)}
#wrap{display:grid;grid-template-columns:1.2fr .9fr;gap:12px;padding:12px;min-height:100vh}
img,#stage video{width:100%;background:#000;border-radius:8px;max-height:54vh;object-fit:contain}
aside{background:var(--panel);border-radius:8px;padding:12px;overflow:auto}
h1{font-size:17px;margin:0 0 6px}.muted{color:var(--muted);font-size:12px;line-height:1.35}
.stat{display:flex;justify-content:space-between;gap:8px;margin:4px 0;font-size:12px}
.stat b{font-variant-numeric:tabular-nums}
#state{font-size:18px;color:var(--ok);margin:8px 0}
table{width:100%;border-collapse:collapse;font-size:11px;margin-top:8px}
th,td{border-bottom:1px solid #243049;padding:4px 3px;text-align:left}
tr.speaking td{color:var(--ok);font-weight:600}
#dbg{font-family:ui-monospace,menlo,monospace;font-size:10px;white-space:pre-wrap;background:#0a0f18;padding:8px;border-radius:6px;max-height:220px;overflow:auto}
.warn{color:#f0c14a}.bad{color:var(--bad)}
"""


def page_bridge(host: str) -> bytes:
    """Render the bridge-mode debug page."""
    return f"""<!doctype html><html><head><meta charset=utf-8>
<title>ASD debug · bridge</title><style>{PAGE_CSS}</style></head><body>
<div id=wrap>
 <div>
  <img id=view alt=frame>
  <p class=muted>Yellow tick = calibrated DoA on angle bar. Dots = face bearings. Green box = active speaker.
  Bridging production <code>:8765</code> (close this if you switch to live-av).</p>
 </div>
 <aside>
  <h1>ASD debug (DoA ↔ face)</h1>
  <div id=state>—</div>
  <div class=stat><span>Speech raw / held</span><b id=speech>—</b></div>
  <div class=stat><span>DoA raw</span><b id=doa>—</b></div>
  <div class=stat><span>DoA calibrated</span><b id=doacal>—</b></div>
  <div class=stat><span>DoA−cam offset</span><b id=offset>—</b></div>
  <div class=stat><span>Head / body yaw (robot reference)</span><b id=heading>—</b></div>
  <div class=stat><span>Head yaw relative to body</span><b id=relative>—</b></div>
  <div class=stat><span>Voice bearing (receipt-aligned, robot reference)</span><b id=world>—</b></div>
  <div class=stat><span>Room heading</span><b>Unavailable · no room reference</b></div>
  <div class=stat><span>VAD / firmware speech</span><b id=vad>—</b></div>
  <div class=stat><span>DoA transport age / firmware age</span><b id=age>—</b></div>
  <div class=stat><span>Speaker proposal / gaze</span><b id=proposal>—</b></div>
  <div class=stat><span>Active IDs</span><b id=active>—</b></div>
  <div class=stat><span>Backend</span><b id=backend>—</b></div>
  <div class=stat><span>Neural ASD</span><b id=neural>—</b></div>
  <div class=stat><span>Lat loop/doa/vis/asd</span><b id=lat>—</b></div>
  <div class="muted warn" id=neuralNote></div>
  <div class=muted id=reason></div>
  <table><thead><tr>
   <th>ID</th><th>Name</th><th>Role</th><th>LR-ASD</th><th>Mouth</th><th>Face bearing°</th><th>Error°</th><th>Note</th>
  </tr></thead><tbody id=rows></tbody></table>
  <h1 style="margin-top:12px">Coordinate debug</h1>
  <div id=dbg></div>
 </aside>
</div>
<script>
async function tick(){{
  try{{
    const d=await (await fetch('/state.json',{{cache:'no-store'}})).json();
    document.getElementById('state').textContent=d.state||'—';
    document.getElementById('speech').textContent=`${{d.speech_detected_raw}} / ${{d.speech_detected_held}}`;
    document.getElementById('doa').textContent=d.doa_angle_rad==null?'—':
      `${{d.doa_angle_rad.toFixed(3)}} rad (${{(d.doa_angle_deg||0).toFixed(1)}}°)`;
    document.getElementById('doacal').textContent=d.doa_calibrated_rad==null?'—':
      `${{d.doa_calibrated_rad.toFixed(3)}} rad (${{(d.doa_calibrated_deg||0).toFixed(1)}}°)`;
    document.getElementById('offset').textContent=
      `${{(d.doa_offset_rad||0).toFixed(3)}} rad (${{(d.doa_offset_deg||0).toFixed(1)}}°)`;
    const c=d.calibration||{{}}, p=d.pose||{{}}, s=d.speaker_proposal||{{}}, t=d.timing||{{}};
    const deg=x=>x==null?'—':x.toFixed(1)+'°';
    document.getElementById('offset').textContent += ' · '+(c.locked?'locked':'—')+' · '+(c.source||'—');
    document.getElementById('heading').textContent=deg(p.head_reference_deg)+' / '+deg(p.body_reference_deg);
    document.getElementById('relative').textContent=deg(p.head_relative_to_body_deg);
    document.getElementById('world').textContent=deg(p.voice_reference_deg);
    document.getElementById('vad').textContent=(s.vad_speech??'unavailable')+' / '+(t.doa_received_mono!=null ? d.speech_detected_raw : 'unavailable');
    document.getElementById('age').textContent=(t.doa_transport_stale?'stale · ':'')+
      (t.doa_receipt_age_s==null?'—':Math.round(t.doa_receipt_age_s*1000)+' ms')+' / unknown';
    document.getElementById('proposal').textContent=(s.status||'UNKNOWN')+' · '+(s.candidate_track_id??'—')+
      ' · '+(s.reason||'—')+' · shadow, gaze off';
    document.getElementById('active').textContent=(d.active_ids||[]).join(', ')||'∅';
    document.getElementById('backend').textContent=d.asd_backend||'—';
    const neuralOk=!!d.neural_asd_available;
    document.getElementById('neural').textContent=neuralOk?'AVAILABLE':'UNAVAILABLE';
    document.getElementById('neural').style.color=neuralOk?'var(--ok)':'var(--bad)';
    document.getElementById('neuralNote').textContent=neuralOk?'':
      ('Neural ASD unavailable: '+(d.neural_asd_reason||'—')+' — will NOT green-box from DoA alone with 2+ faces.');
    const L=d.latencies_ms||{{}};
    document.getElementById('lat').textContent=[L.loop,L.doa,L.vision,L.asd].map(x=>x==null?'—':(+x).toFixed(0)).join('/')+' ms';
    document.getElementById('reason').textContent=d.reason||'';
    const tb=document.getElementById('rows'); tb.innerHTML='';
    for(const t of (d.tracks||[])){{
      const tr=document.createElement('tr');
      if(t.speaking) tr.className='speaking';
      for (const value of [t.id, t.name, t.role || '', t.asd_score?.toFixed(2) ?? '—',
          t.mouth_motion?.toFixed(2) ?? '—', deg(t.face_bearing_deg), deg(t.angular_error_deg), t.decide_note||'']) {{
        const cell=document.createElement('td');
        cell.textContent=String(value);
        tr.appendChild(cell);
      }}
      tb.appendChild(tr);
    }}
    document.getElementById('dbg').textContent=JSON.stringify({{debug:d.debug,errors:d.errors,pose:d.pose,timing:d.timing,proposal:d.speaker_proposal,frame_id:d.frame_id,source:d.source,av:d.av_posts,audio:d.audio_posts}},null,2);
    document.getElementById('view').src='/frame.jpg?ts='+Date.now();
  }}catch(e){{}}
  setTimeout(tick,180);
}}
tick();
</script></body></html>""".encode()


def page_live_av(host: str) -> bytes:
    """Render the live-AV debug page."""
    # offerToReceiveAudio:true — production Face Insight currently requests VIDEO ONLY.
    return f"""<!doctype html><html><head><meta charset=utf-8>
<title>ASD live-av · LR-ASD</title><style>{PAGE_CSS}
#stage{{position:relative}} #stage canvas{{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}}
</style></head><body>
<div id=wrap>
 <div id=stage>
  <video id=live autoplay playsinline muted></video>
  <p class=muted id=status>Connect as <b>sole</b> WebRTC consumer — close Face Insight :8765 first.
  Host={host}. AudioWorklet + requestVideoFrameCallback → server LR-ASD.</p>
 </div>
 <aside>
  <h1>Live AV · LR-ASD</h1>
  <div id=state>—</div>
  <div class=stat><span>Speech raw/held</span><b id=speech>—</b></div>
  <div class=stat><span>DoA cal</span><b id=doacal>—</b></div>
  <div class=stat><span>Backend</span><b id=backend>—</b></div>
  <div class=stat><span>Neural ASD</span><b id=neural>—</b></div>
  <div class=stat><span>AV / audio posts</span><b id=posts>—</b></div>
  <div class="muted warn" id=neuralNote></div>
  <div class=muted id=reason></div>
  <table><thead><tr><th>ID</th><th>Role</th><th>LR-ASD</th><th>Mouth</th><th>DoA°</th><th>Note</th></tr></thead><tbody id=rows></tbody></table>
  <div id=dbg></div>
 </aside>
</div>
<script type=module>
import GstWebRTCAPI from "/static/gstwebrtc-api.esm.js";
const host = {json.dumps(host)};
const video = document.getElementById('live');
const status = document.getElementById('status');
let session=null, posts=0, audioCtx=null, workletReady=false;

function setStatus(m, ok=true){{ status.textContent=m; status.className=ok?'muted':'muted bad'; }}

async function setupAudioFromTrack(track){{
  if(audioCtx) return;
  audioCtx = new AudioContext({{sampleRate:16000}});
  await audioCtx.audioWorklet.addModule('/static/audio_worklet.js');
  const src = audioCtx.createMediaStreamSource(new MediaStream([track]));
  const node = new AudioWorkletNode(audioCtx, 'pcm-tap');
  node.port.onmessage = async (ev) => {{
    try {{
      await fetch('/ingest_audio', {{method:'POST', headers:{{'Content-Type':'application/octet-stream'}}, body:ev.data}});
      posts++;
    }} catch(_){{}}
  }};
  src.connect(node); // do not connect to destination (no local playback required)
  workletReady = true;
  setStatus('audio worklet running @ '+audioCtx.sampleRate+' Hz');
}}

function startVideoPump(){{
  if(!('requestVideoFrameCallback' in HTMLVideoElement.prototype)){{
    setInterval(grab, 66);
    return;
  }}
  const tick = () => {{ grab(); video.requestVideoFrameCallback(tick); }};
  video.requestVideoFrameCallback(tick);
}}

let grabbing=false, lastGrab=0;
async function grab(){{
  if(grabbing || !video.videoWidth || video.readyState<2) return;
  const now=performance.now();
  if(now-lastGrab < 40) return; // ~25 Hz cap
  grabbing=true; lastGrab=now;
  try{{
    const c=document.createElement('canvas');
    c.width=video.videoWidth; c.height=video.videoHeight;
    c.getContext('2d').drawImage(video,0,0);
    const blob=await new Promise(r=>c.toBlob(r,'image/jpeg',0.7));
    if(blob){{
      await fetch('/ingest_jpeg',{{method:'POST', headers:{{'Content-Type':'image/jpeg'}}, body:blob}});
      posts++;
    }}
  }}catch(_){{}}
  finally{{ grabbing=false; }}
}}

function attachProducer(api, producer){{
  if(session) return;
  session = api.createConsumerSessionWithOfferOptions(producer.id, {{
    offerToReceiveAudio: true,
    offerToReceiveVideo: true,
  }});
  session.addEventListener('error', ev => setStatus('WebRTC error: '+(ev.message||ev.type), false));
  session.addEventListener('streamsChanged', async () => {{
    const streams=session.streams; if(!streams.length) return;
    const s=streams[0];
    video.srcObject=s;
    video.play().catch(()=>{{}});
    const a=s.getAudioTracks()[0];
    if(a) await setupAudioFromTrack(a);
    else setStatus('WARNING: no audio track on WebRTC — LR-ASD will lack mic PCM', false);
    startVideoPump();
    setStatus('live AV pumping (~25Hz video'+(a?', audio worklet':'')+')');
  }});
  session.connect();
}}

const api=new GstWebRTCAPI({{
  signalingServerUrl:'ws://'+host+':8443',
  meta:{{name:'reachy-asd-live'}},
  webrtcConfig:{{iceTransportPolicy:'all', bundlePolicy:'max-bundle'}},
}});
api.registerPeerListener({{ producerAdded(p){{ attachProducer(api,p); }} }});
for(const p of api.getAvailableProducers()) attachProducer(api,p);

async function tick(){{
  try{{
    const d=await (await fetch('/state.json',{{cache:'no-store'}})).json();
    document.getElementById('state').textContent=d.state||'—';
    document.getElementById('speech').textContent=`${{d.speech_detected_raw}} / ${{d.speech_detected_held}}`;
    document.getElementById('doacal').textContent=d.doa_calibrated_rad==null?'—':
      `${{d.doa_calibrated_rad.toFixed(3)}} (${{(d.doa_calibrated_deg||0).toFixed(1)}}°) offset=${{(d.doa_offset_deg||0).toFixed(1)}}°`;
    document.getElementById('backend').textContent=d.asd_backend||'—';
    const neuralOk=!!d.neural_asd_available;
    document.getElementById('neural').textContent=neuralOk?'AVAILABLE':'UNAVAILABLE';
    document.getElementById('neural').style.color=neuralOk?'var(--ok)':'var(--bad)';
    document.getElementById('neuralNote').textContent=neuralOk?'':
      ('Neural ASD unavailable: '+(d.neural_asd_reason||'—'));
    document.getElementById('posts').textContent=`${{d.av_posts||0}} / ${{d.audio_posts||0}} (localGrab=${{posts}})`;
    document.getElementById('reason').textContent=d.reason||'';
    const tb=document.getElementById('rows'); tb.innerHTML='';
    for(const t of (d.tracks||[])){{
      const tr=document.createElement('tr'); if(t.speaking) tr.className='speaking';
      tr.innerHTML=`<td>${{t.id}}</td><td>${{t.role||''}}</td>
        <td>${{t.asd_score==null?'—':t.asd_score.toFixed(2)}}</td>
        <td>${{t.mouth_motion==null?'—':t.mouth_motion.toFixed(2)}}</td>
        <td>${{t.angular_error_deg==null?'—':t.angular_error_deg.toFixed(1)}}</td>
        <td>${{t.decide_note||''}}</td>`;
      tb.appendChild(tr);
    }}
    document.getElementById('dbg').textContent=JSON.stringify({{debug:d.debug,errors:d.errors,neural:d.neural_asd_reason}},null,2);
  }}catch(_){{}}
  setTimeout(tick,200);
}}
tick();
</script></body></html>""".encode()


def make_handler(exp: ASDExperiment, robot_host: str):
    """Build the HTTP handler class serving the dashboard and ingest endpoints for ``exp``."""

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path in ("/", "/index.html"):
                body = page_live_av(robot_host) if exp.mode == "live-av" else page_bridge(robot_host)
                self._send(200, body, "text/html; charset=utf-8")
                return
            if path == "/state.json":
                self._send(200, json.dumps(exp.snapshot()).encode(), "application/json")
                return
            if path in ("/frame.jpg", "/frame.jpeg"):
                body = exp.jpeg()
                if not body:
                    self.send_response(503)
                    self.end_headers()
                    return
                self._send(200, body, "image/jpeg")
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :]
                f = (STATIC / rel).resolve()
                if not str(f).startswith(str(STATIC.resolve())) or not f.is_file():
                    self.send_response(404)
                    self.end_headers()
                    return
                ctype = "application/javascript" if f.suffix in {".js", ".mjs"} else "application/octet-stream"
                self._send(200, f.read_bytes(), ctype)
                return
            self.send_response(404)
            self.end_headers()

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            length = int(self.headers.get("Content-Length") or 0)
            data = self.rfile.read(length) if length else b""
            if parsed.path == "/ingest_audio":
                exp.ingest_audio_pcm16(data)
                self.send_response(204)
                self.end_headers()
                return
            if parsed.path == "/ingest_jpeg":
                exp.ingest_jpeg(data)
                self.send_response(204)
                self.end_headers()
                return
            self.send_response(404)
            self.end_headers()

    return Handler


def main() -> int:
    """Parse arguments and run the ASD debug server."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="192.168.1.141")
    parser.add_argument("--port", type=int, default=8767)
    parser.add_argument("--production-url", default="http://127.0.0.1:8765")
    parser.add_argument(
        "--mode",
        choices=("bridge", "live-av"),
        default="bridge",
        help="bridge=reuse production vision; live-av=sole WebRTC+AudioWorklet (close :8765)",
    )
    parser.add_argument("--calibration", type=Path, help="Load a held-out-validated, locked calibration JSON")
    parser.add_argument("--lrasd", action="store_true", help="Load LR-ASD weights if torch available")
    parser.add_argument("--probe-doa", action="store_true")
    args = parser.parse_args()

    if args.probe_doa:
        client = DoAClient(f"http://{args.host}:8000/api/state/doa")
        for i in range(8):
            s = client.sample()
            print(
                f"[{i}] ok={s.ok} speech={s.speech_detected} "
                f"angle={s.angle_rad} latency_ms={s.latency_ms:.1f} err={s.error}"
            )
            time.sleep(0.25)
        return 0

    try:
        calibration = Calibration.load(args.calibration) if args.calibration else Calibration()
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    enable = args.lrasd or args.mode == "live-av"
    exp = ASDExperiment(
        host=args.host,
        production_url=args.production_url,
        mode=args.mode,
        enable_lrasd=enable,
        calibration=calibration,
    )
    exp.start()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(exp, args.host))
    print(f"ASD dashboard: http://127.0.0.1:{args.port}/  mode={args.mode}", flush=True)
    print(f"  LR-ASD loaded: {exp.lrasd is not None}", flush=True)
    if args.mode == "live-av":
        print("  Close http://127.0.0.1:8765/ first (sole WebRTC consumer).", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        exp.stop()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
