"""Causal active-speaker fusion: calibrated DoA + optional AV scores.

Diagnosed failure modes (live robot):
  1. Fixed yaw bias ~0.4 rad between ReSpeaker DoA and camera optical axis —
     absolute Gaussian matching rejected a centered speaker.
  2. ``speech_detected`` flickers; zeroing scores on every False frame dropped
     the speaker continuously.
  3. Absolute score thresholds without relative ranking / calibration.

This module calibrates DoA→camera offset online, holds speech through short
gaps, and ranks faces by angular error. Face *size* is never used as a prior.
"""

from __future__ import annotations

import math
import threading
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# Wireless cam intrinsics at 1280x720 (production calibration stub).
_FX = 667.26921422
_CX = 635.29201994
# Horizontal half-FOV ≈ atan(cx/fx) — hard gate, not a soft “turn up threshold”.
_HFOV_HALF = math.atan(_CX / _FX)  # ~0.76 rad


class SceneState(str, Enum):
    SILENCE = "silence"
    UNKNOWN = "unknown_speaker"
    VISIBLE = "visible_speaker"
    OFFSCREEN = "offscreen_speaker"
    OVERLAP = "overlapping_speech"


@dataclass
class TrackScore:
    track_id: int
    name: str
    box: list[int]
    u_px: float
    face_bearing_rad: float
    doa_raw_rad: float | None
    doa_calibrated_rad: float | None
    angular_error_rad: float | None
    doa_score: float
    asd_score: float | None
    combined: float
    speaking: bool
    decide_note: str


@dataclass
class FuseResult:
    state: SceneState
    tracks: list[TrackScore]
    doa_angle: float | None
    doa_calibrated: float | None
    doa_offset_rad: float
    speech_detected_raw: bool
    speech_detected_held: bool
    active_ids: list[int]
    latency_ms: float
    switch_latency_ms: float | None
    reason: str
    asd_backend: str
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass
class FuseConfig:
    # Matching uses angular *error* after offset calibration — not a looser score cut.
    max_match_error_rad: float = 0.40  # ~23°; inside FOV, outside = reject
    ambiguous_margin_rad: float = 0.12  # if top-two errors within this → unknown/overlap
    asd_weight: float = 0.65
    doa_weight: float = 0.35
    speech_hold_s: float = 0.45  # bridge DoA speech flicker
    offset_ema: float = 0.08  # slow online DoA−camera yaw calibration
    offset_clamp_rad: float = 0.70


class ActiveSpeakerFuser:
    """Rolling causal fusion — current + past only."""

    def __init__(self, config: FuseConfig | None = None) -> None:
        self.config = config or FuseConfig()
        self._last_active: set[int] = set()
        self._last_switch_latency_ms: float | None = None
        self._speech_on_since: float | None = None
        self._last_speech_true_at: float | None = None
        # Seed from live calibration on this Wireless unit (~−23° DoA vs camera).
        # Online EMA continues to refine when a single face is speaking.
        self._doa_offset_rad = -0.40
        self._offset_samples = 0

    @property
    def doa_offset_rad(self) -> float:
        return self._doa_offset_rad

    def fuse(
        self,
        *,
        tracks: list[dict[str, Any]],
        width: int,
        height: int,
        doa_angle: float | None,
        speech_detected: bool,
        asd_scores: dict[int, float] | None,
        asd_backend: str,
        now: float | None = None,
        camera_mirrored: bool = False,
    ) -> FuseResult:
        t0 = time.perf_counter()
        now = time.monotonic() if now is None else now
        cfg = self.config
        asd_scores = asd_scores or {}

        speech_raw = bool(speech_detected)
        if speech_raw:
            self._last_speech_true_at = now
            if self._speech_on_since is None:
                self._speech_on_since = now
        speech_held = False
        if self._last_speech_true_at is not None:
            speech_held = (now - self._last_speech_true_at) <= cfg.speech_hold_s
        if not speech_held:
            self._speech_on_since = None

        # Online offset: single visible face + held speech → DoA should match that face.
        visible_boxes = [
            tr
            for tr in tracks
            if (b := list(tr.get("box") or [0, 0, 0, 0]))
            and len(b) >= 4
            and b[2] > 1
            and b[3] > 1
        ]
        if (
            speech_held
            and doa_angle is not None
            and len(visible_boxes) == 1
            and (asd_scores.get(int(visible_boxes[0].get("id", -1))) in (None, 0) or True)
        ):
            u = _face_u(visible_boxes[0]["box"], width, camera_mirrored)
            face_b = _face_bearing_rad(u)
            # offset := doa - face_bearing  (so calibrated_doa = doa - offset ≈ face)
            sample = float(doa_angle) - face_b
            sample = max(-cfg.offset_clamp_rad, min(cfg.offset_clamp_rad, sample))
            a = cfg.offset_ema if self._offset_samples else 1.0
            self._doa_offset_rad = (1 - a) * self._doa_offset_rad + a * sample
            self._offset_samples += 1

        doa_cal = None if doa_angle is None else float(doa_angle) - self._doa_offset_rad

        scored: list[TrackScore] = []
        for tr in tracks:
            tid = int(tr.get("id", -1))
            box = list(tr.get("box") or [0, 0, 0, 0])
            if len(box) < 4 or box[2] <= 1 or box[3] <= 1:
                continue
            u = _face_u(box, width, camera_mirrored)
            face_b = _face_bearing_rad(u)
            err = None if doa_cal is None else abs(doa_cal - face_b)
            # Score from angular error only (after calibration). No face-size term.
            if err is None or not speech_held:
                doa_s = 0.0
                note = "no_speech_hold" if not speech_held else "no_doa_angle"
            elif err > cfg.max_match_error_rad:
                doa_s = 0.0
                note = f"reject_err={err:.3f}>{cfg.max_match_error_rad:.3f}rad"
            else:
                # Map error∈[0,max] → score∈[1,0]
                doa_s = 1.0 - (err / cfg.max_match_error_rad)
                note = f"err={err:.3f}rad ok"

            asd_s = asd_scores.get(tid)
            if asd_s is None:
                combined = doa_s
            else:
                # Neural ASD dominates when present; DoA is spatial prior only.
                combined = cfg.doa_weight * doa_s + cfg.asd_weight * float(asd_s)
                note += f" asd={float(asd_s):.3f}"

            scored.append(
                TrackScore(
                    track_id=tid,
                    name=str(tr.get("name") or f"Person{tid}"),
                    box=[int(v) for v in box[:4]],
                    u_px=u,
                    face_bearing_rad=face_b,
                    doa_raw_rad=doa_angle,
                    doa_calibrated_rad=doa_cal,
                    angular_error_rad=err,
                    doa_score=doa_s,
                    asd_score=None if asd_s is None else float(asd_s),
                    combined=combined,
                    speaking=False,
                    decide_note=note,
                )
            )

        # Relative ranking by angular error (then combined).
        scored.sort(
            key=lambda t: (
                t.angular_error_rad if t.angular_error_rad is not None else 99.0,
                -t.combined,
            )
        )
        state, active, reason = self._decide(scored, speech_held, doa_cal, asd_backend)
        for t in scored:
            t.speaking = t.track_id in active
            if t.speaking and "select" not in t.decide_note:
                t.decide_note = "SELECTED " + t.decide_note
            elif not t.speaking and speech_held and "reject" not in t.decide_note and "SELECTED" not in t.decide_note:
                if active:
                    t.decide_note = "not_best " + t.decide_note
                elif t.decide_note.startswith("err="):
                    t.decide_note = "rejected_by_policy " + t.decide_note

        active_set = set(active)
        if active_set != self._last_active and active_set:
            ref = self._speech_on_since or now
            self._last_switch_latency_ms = max(0.0, (now - ref) * 1000.0)
        self._last_active = active_set

        debug = {
            "fx": _FX,
            "cx": _CX,
            "hfov_half_rad": _HFOV_HALF,
            "doa_units": "radians; 0=left, pi/2=front, pi=right (ReSpeaker / SDK)",
            "camera_frame": "head-mounted optical; +u is camera-right in raw.jpg",
            "mic_frame": "head-mounted array; DoA REST is head-relative (no body yaw applied)",
            "bearing_model": "pi/2 + atan2(u-cx, fx)  [optionally mirrored u]",
            "camera_mirrored": camera_mirrored,
            "doa_offset_rad": self._doa_offset_rad,
            "offset_samples": self._offset_samples,
            "max_match_error_rad": cfg.max_match_error_rad,
            "speech_hold_s": cfg.speech_hold_s,
            "width": width,
            "height": height,
        }

        return FuseResult(
            state=state,
            tracks=scored,
            doa_angle=doa_angle,
            doa_calibrated=doa_cal,
            doa_offset_rad=self._doa_offset_rad,
            speech_detected_raw=speech_raw,
            speech_detected_held=speech_held,
            active_ids=active,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            switch_latency_ms=self._last_switch_latency_ms,
            reason=reason,
            asd_backend=asd_backend,
            debug=debug,
        )

    def _decide(
        self,
        scored: list[TrackScore],
        speech_held: bool,
        doa_cal: float | None,
        asd_backend: str,
    ) -> tuple[SceneState, list[int], str]:
        cfg = self.config
        if not speech_held:
            return SceneState.SILENCE, [], "speech_hold=false (raw DoA speech false long enough)"

        if not scored:
            return SceneState.OFFSCREEN, [], "speech held but no visible face tracks"

        # Prefer neural ASD if every track has a score.
        if all(t.asd_score is not None for t in scored):
            by_asd = sorted(scored, key=lambda t: -(t.asd_score or 0.0))
            best, second = by_asd[0], by_asd[1] if len(by_asd) > 1 else None
            if (best.asd_score or 0.0) < 0.55:
                return SceneState.UNKNOWN, [], (
                    f"LR-ASD best={best.asd_score:.2f}<0.55 — refuse forced assign"
                )
            if second and (best.asd_score or 0) - (second.asd_score or 0) < 0.08:
                if (second.asd_score or 0) >= 0.55:
                    return (
                        SceneState.OVERLAP,
                        [best.track_id, second.track_id],
                        "two LR-ASD scores within 0.08",
                    )
                return SceneState.UNKNOWN, [], "LR-ASD top-two too close"
            return SceneState.VISIBLE, [best.track_id], f"LR-ASD selected track {best.track_id}"

        best = scored[0]
        second = scored[1] if len(scored) > 1 else None
        if best.angular_error_rad is None:
            return SceneState.UNKNOWN, [], "speech held but DoA angle missing"

        if best.angular_error_rad > cfg.max_match_error_rad:
            return SceneState.OFFSCREEN, [], (
                f"best angular_error={best.angular_error_rad:.3f}rad "
                f"> max_match_error={cfg.max_match_error_rad:.3f}rad "
                f"(doa_cal={doa_cal}; offset={self._doa_offset_rad:.3f})"
            )

        # Multi-face DoA: only assign when one face is clearly closer to the sound
        # direction than the runner-up. Ambiguous bearings stay UNKNOWN so a silent
        # listener is not green-boxed just for being nearby.
        if second is not None and second.angular_error_rad is not None:
            margin = float(second.angular_error_rad) - float(best.angular_error_rad)
            if margin < cfg.ambiguous_margin_rad:
                return (
                    SceneState.UNKNOWN,
                    [],
                    f"multi_face_doa_ambiguous margin={margin:.3f}<{cfg.ambiguous_margin_rad:.3f}rad "
                    f"best={best.track_id} err={best.angular_error_rad:.3f} "
                    f"second={second.track_id} err={second.angular_error_rad:.3f}",
                )
            return (
                SceneState.VISIBLE,
                [best.track_id],
                f"multi_face_doa track {best.track_id} err={best.angular_error_rad:.3f}rad "
                f"margin={margin:.3f}rad offset={self._doa_offset_rad:.3f} backend={asd_backend}",
            )

        return (
            SceneState.VISIBLE,
            [best.track_id],
            f"single_face_doa track {best.track_id} err={best.angular_error_rad:.3f}rad "
            f"offset={self._doa_offset_rad:.3f} backend={asd_backend}",
        )


def _face_u(box: list[int], width: int, mirrored: bool) -> float:
    u = float(box[0] + box[2] * 0.5)
    if mirrored:
        u = float(width - 1) - u
    return u


def _face_bearing_rad(u: float) -> float:
    """Camera-right positive in image → DoA-style bearing (0 left … π right)."""
    bearing = math.pi / 2.0 + math.atan2(u - _CX, _FX)
    return min(math.pi, max(0.0, bearing))


@dataclass
class DoAHint:
    """Latest raw daemon DoA sample (head frame; not world-yaw)."""

    angle_rad: float | None = None
    speech_detected: bool = False
    ok: bool = False
    latency_ms: float = 0.0
    error: str | None = None
    updated_at: float = 0.0


class DoAHintPoller:
    """Background GET ``/api/state/doa`` — no media, no motors, no torch.

    Keeps Face Insight speaking flags cheap (~5 Hz) without a second WebRTC
    consumer or LR-ASD on the production path.
    """

    def __init__(
        self,
        url: str,
        *,
        interval_s: float = 0.2,
        timeout_s: float = 0.25,
    ) -> None:
        self.url = url.rstrip("/")
        self.interval_s = max(0.1, float(interval_s))
        self.timeout_s = max(0.1, float(timeout_s))
        self._lock = threading.Lock()
        self._hint = DoAHint()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop,
            name="doa-hint-poller",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.0)
        self._thread = None

    def snapshot(self) -> DoAHint:
        with self._lock:
            return DoAHint(
                angle_rad=self._hint.angle_rad,
                speech_detected=self._hint.speech_detected,
                ok=self._hint.ok,
                latency_ms=self._hint.latency_ms,
                error=self._hint.error,
                updated_at=self._hint.updated_at,
            )

    def _loop(self) -> None:
        import json
        import urllib.request

        while not self._stop.is_set():
            t0 = time.perf_counter()
            hint = DoAHint(updated_at=time.monotonic())
            try:
                req = urllib.request.Request(self.url, method="GET")
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    raw = json.loads(resp.read().decode("utf-8"))
                hint.latency_ms = (time.perf_counter() - t0) * 1000.0
                if isinstance(raw, dict):
                    angle = raw.get("angle")
                    hint.angle_rad = float(angle) if angle is not None else None
                    hint.speech_detected = bool(raw.get("speech_detected"))
                    hint.ok = True
                else:
                    hint.error = "doa_null"
            except Exception as exc:  # noqa: BLE001 — surface in overlay only
                hint.latency_ms = (time.perf_counter() - t0) * 1000.0
                hint.error = str(exc)
            with self._lock:
                self._hint = hint
            self._stop.wait(self.interval_s)
