"""Multimodal speaker attribution — LR-ASD primary, lip/DoA supporting only.

Failure mode this fixes
-----------------------
DoA-only ranking picks the face *nearest the mic angle* even when that person
is silent. With two people in frame that is frequently wrong.

Policy
------
* ``VISIBLE_SPEAKER`` for *multiple* faces requires a usable neural ASD score
  gap (LR-ASD). DoA alone must not force a visible speaker.
* Single visible face + held speech may use DoA/VAD as a weak prior only when
  neural ASD is unavailable (still labeled ``backend=doa_fallback_single``).
* Lip motion is supporting evidence — never sufficient alone.
* Missing/stale neural evidence → honest ``UNKNOWN`` / ``neural_asd_unavailable``.
"""

from __future__ import annotations
import math
import time
from enum import Enum
from typing import Any
from dataclasses import field, dataclass

from calibration import Calibration


class AttrState(str, Enum):
    """Overall speaker-attribution state for a frame."""

    SILENCE = "silence"
    VISIBLE_SPEAKER = "visible_speaker"
    MULTIPLE_SPEAKERS = "multiple_speakers"
    OFFSCREEN_SPEAKER = "offscreen_speaker"
    UNKNOWN_SPEAKER = "unknown_speaker"


@dataclass
class TrackEvidence:
    """Per-track evidence and the resulting speaking role."""

    track_id: int
    name: str
    box: list[int]
    face_bearing_rad: float | None = None
    doa_error_rad: float | None = None
    doa_score: float = 0.0
    lrasd_score: float | None = None
    mouth_motion: float | None = None  # 0..1 supporting only
    mouth_aspect: float | None = None
    combined: float = 0.0
    role: str = "uncertain"  # speaking | listening | uncertain
    reason: str = ""


@dataclass
class AttributionResult:
    """Attribution outcome for one frame, with speech, DoA and backend details."""

    state: AttrState
    active_ids: list[int]
    tracks: list[TrackEvidence]
    reason: str
    backend: str
    neural_asd_available: bool
    neural_asd_reason: str
    speech_detected_raw: bool
    speech_detected_held: bool
    doa_angle_rad: float | None
    doa_calibrated_rad: float | None
    doa_offset_rad: float
    latency_ms: float
    debug: dict[str, Any] = field(default_factory=dict)


@dataclass
class AttributionConfig:
    """Thresholds, fusion weights and hold times for speaker attribution."""

    # Neural gate (primary)
    lrasd_speak_min: float = 0.55
    lrasd_margin: float = 0.10
    lrasd_overlap_band: float = 0.08
    # Supporting weights — only applied when neural scores exist
    w_lrasd: float = 0.75
    w_mouth: float = 0.15
    w_doa: float = 0.10
    # Temporal
    speech_hold_s: float = 0.45
    switch_hold_s: float = 0.55
    # DoA geometry (supporting / single-face fallback only)
    max_doa_error_rad: float = 0.40
    allow_doa_single_face_fallback: bool = False


# Wireless cam intrinsics @ 1280x720 (same stub as production)
_FX = 667.26921422
_CX = 635.29201994


class SpeakerAttributionManager:
    """Causal multimodal attribution with honest neural-availability reporting."""

    def __init__(self, config: AttributionConfig | None = None, *, calibration: Calibration | None = None) -> None:
        """Store the config and calibration and reset speech and active-speaker holds."""
        self.cfg = config or AttributionConfig()
        self.calibration = calibration or Calibration()
        self._last_speech_true_at: float | None = None
        self._held_active: list[int] = []
        self._held_until: float = 0.0

    @property
    def doa_offset_rad(self) -> float:
        """Return the calibrated DoA offset in radians."""
        return self.calibration.offset_rad

    def attribute(
        self,
        *,
        tracks: list[dict[str, Any]],
        width: int,
        height: int,
        doa_angle: float | None,
        speech_detected: bool,
        lrasd_scores: dict[int, float] | None,
        mouth_motion: dict[int, float] | None = None,
        mouth_aspect: dict[int, float] | None = None,
        asd_backend: str,
        neural_ready: bool,
        neural_block_reason: str = "",
        now: float | None = None,
        camera_mirrored: bool = False,
    ) -> AttributionResult:
        """Attribute the current speech to visible tracks from DoA, LR-ASD and mouth evidence."""
        t0 = time.perf_counter()
        now = time.monotonic() if now is None else now
        cfg = self.cfg
        lrasd_scores = dict(lrasd_scores or {})
        mouth_motion = dict(mouth_motion or {})
        mouth_aspect = dict(mouth_aspect or {})

        speech_raw = bool(speech_detected)
        if speech_raw:
            self._last_speech_true_at = now
        speech_held = self._last_speech_true_at is not None and (now - self._last_speech_true_at) <= cfg.speech_hold_s

        visible = []
        for tr in tracks:
            box = list(tr.get("box") or [])
            if len(box) < 4 or box[2] <= 1 or box[3] <= 1:
                continue
            visible.append(tr)

        doa_cal = None if doa_angle is None else float(doa_angle) - self.calibration.offset_rad

        scored: list[TrackEvidence] = []
        for tr in visible:
            tid = int(tr.get("id", -1))
            box = [int(v) for v in list(tr.get("box"))[:4]]
            u = _face_u(box, width, camera_mirrored)
            face_b = _face_bearing_rad(u * 1280 / width) if width > 0 else math.pi / 2
            err = None if doa_cal is None else abs(doa_cal - face_b)
            if err is None or not speech_held:
                doa_s = 0.0
            elif err > cfg.max_doa_error_rad:
                doa_s = 0.0
            else:
                doa_s = 1.0 - (err / cfg.max_doa_error_rad)

            lr = lrasd_scores.get(tid)
            mm = mouth_motion.get(tid)
            ma = mouth_aspect.get(tid)

            if lr is None:
                combined = 0.0
                reason = "no_lrasd_score"
            else:
                m = 0.0 if mm is None else float(mm)
                combined = cfg.w_lrasd * float(lr) + cfg.w_mouth * m + cfg.w_doa * doa_s
                reason = f"lrasd={float(lr):.2f} mouth={m:.2f} doa={doa_s:.2f}"

            scored.append(
                TrackEvidence(
                    track_id=tid,
                    name=str(tr.get("name") or f"Person {tid}"),
                    box=box,
                    face_bearing_rad=face_b,
                    doa_error_rad=err,
                    doa_score=doa_s,
                    lrasd_score=None if lr is None else float(lr),
                    mouth_motion=None if mm is None else float(mm),
                    mouth_aspect=None if ma is None else float(ma),
                    combined=combined,
                    role="uncertain",
                    reason=reason,
                )
            )

        neural_available = bool(neural_ready) and any(t.lrasd_score is not None for t in scored)
        neural_reason = neural_block_reason
        if neural_ready and not neural_available and speech_held and scored:
            neural_reason = neural_reason or "lrasd_warming_insufficient_av_window"

        state, active, decide_reason, backend = self._decide(
            scored=scored,
            speech_held=speech_held,
            doa_cal=doa_cal,
            neural_available=neural_available,
            asd_backend=asd_backend,
            now=now,
        )

        # Hysteresis: keep previous speaker briefly unless silence / strong flip.
        if (
            state == AttrState.VISIBLE_SPEAKER
            and self._held_active
            and active
            and active != self._held_active
            and now < self._held_until
        ):
            # Only override hold if new speaker has clearly higher neural score.
            old_id = self._held_active[0]
            new_id = active[0]
            old_lr = next((t.lrasd_score for t in scored if t.track_id == old_id), None)
            new_lr = next((t.lrasd_score for t in scored if t.track_id == new_id), None)
            if old_lr is not None and new_lr is not None and (new_lr - old_lr) < cfg.lrasd_margin:
                active = list(self._held_active)
                decide_reason = f"hysteresis_hold {old_id}; " + decide_reason
            else:
                self._held_active = list(active)
                self._held_until = now + cfg.switch_hold_s
        elif state == AttrState.VISIBLE_SPEAKER and active:
            if active != self._held_active:
                self._held_until = now + cfg.switch_hold_s
            self._held_active = list(active)
        elif state == AttrState.SILENCE:
            self._held_active = []
            self._held_until = 0.0

        active_set = set(active)
        for t in scored:
            if t.track_id in active_set:
                t.role = "speaking"
                t.reason = "SELECTED " + t.reason
            elif speech_held:
                t.role = "listening" if (t.lrasd_score or 0) < cfg.lrasd_speak_min else "uncertain"
            else:
                t.role = "listening" if not speech_held else "uncertain"

        return AttributionResult(
            state=state,
            active_ids=active,
            tracks=scored,
            reason=decide_reason,
            backend=backend,
            neural_asd_available=neural_available,
            neural_asd_reason=neural_reason if not neural_available else "lrasd_scores_ok",
            speech_detected_raw=speech_raw,
            speech_detected_held=speech_held,
            doa_angle_rad=doa_angle,
            doa_calibrated_rad=doa_cal,
            doa_offset_rad=self.calibration.offset_rad,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            debug={
                "policy": "lrasd_primary_doa_support_only",
                "multi_face_doa_force_forbidden": True,
                "visible_count": len(scored),
            },
        )

    def _decide(
        self,
        *,
        scored: list[TrackEvidence],
        speech_held: bool,
        doa_cal: float | None,
        neural_available: bool,
        asd_backend: str,
        now: float,
    ) -> tuple[AttrState, list[int], str, str]:
        cfg = self.cfg
        if not speech_held:
            return AttrState.SILENCE, [], "no_held_speech", asd_backend

        if not scored:
            return (
                AttrState.OFFSCREEN_SPEAKER,
                [],
                "speech_held_but_no_visible_faces",
                asd_backend,
            )

        # --- Multi-face: neural required ---
        if len(scored) > 1:
            if not neural_available:
                return (
                    AttrState.UNKNOWN_SPEAKER,
                    [],
                    "multi_face_without_neural_asd — refuse DoA-only pick (silent listener must not win by mic angle)",
                    "neural_asd_unavailable",
                )
            ranked = sorted(
                [t for t in scored if t.lrasd_score is not None],
                key=lambda t: -float(t.combined),
            )
            if not ranked:
                return (
                    AttrState.UNKNOWN_SPEAKER,
                    [],
                    "multi_face_lrasd_scores_missing",
                    "neural_asd_unavailable",
                )
            best = ranked[0]
            second = ranked[1] if len(ranked) > 1 else None
            if float(best.lrasd_score or 0) < cfg.lrasd_speak_min:
                return (
                    AttrState.UNKNOWN_SPEAKER,
                    [],
                    f"best_lrasd={best.lrasd_score:.2f}<{cfg.lrasd_speak_min} — refuse",
                    "lrasd+doa",
                )
            if second and float(second.lrasd_score or 0) >= cfg.lrasd_speak_min:
                gap = float(best.lrasd_score or 0) - float(second.lrasd_score or 0)
                if gap < cfg.lrasd_overlap_band:
                    return (
                        AttrState.MULTIPLE_SPEAKERS,
                        [best.track_id, second.track_id],
                        f"two_lrasd_within_{cfg.lrasd_overlap_band}",
                        "lrasd+doa",
                    )
            return (
                AttrState.VISIBLE_SPEAKER,
                [best.track_id],
                f"lrasd_selected_{best.track_id} score={best.lrasd_score:.2f}",
                "lrasd+doa",
            )

        # --- Single face ---
        only = scored[0]
        if neural_available and only.lrasd_score is not None:
            if float(only.lrasd_score) >= cfg.lrasd_speak_min:
                return (
                    AttrState.VISIBLE_SPEAKER,
                    [only.track_id],
                    f"single_face_lrasd={only.lrasd_score:.2f}",
                    "lrasd+doa",
                )
            return (
                AttrState.UNKNOWN_SPEAKER,
                [],
                f"single_face_lrasd={only.lrasd_score:.2f}<{cfg.lrasd_speak_min}",
                "lrasd+doa",
            )

        if cfg.allow_doa_single_face_fallback and only.doa_error_rad is not None:
            if only.doa_error_rad <= cfg.max_doa_error_rad:
                return (
                    AttrState.VISIBLE_SPEAKER,
                    [only.track_id],
                    "single_face_doa_fallback (neural unavailable)",
                    "doa_fallback_single",
                )
            return (
                AttrState.OFFSCREEN_SPEAKER,
                [],
                f"single_face_doa_err={only.doa_error_rad:.3f}>max",
                "doa_fallback_single",
            )

        return (
            AttrState.UNKNOWN_SPEAKER,
            [],
            "single_face_but_neural_unavailable_and_doa_unusable",
            "neural_asd_unavailable",
        )


def _face_u(box: list[int], width: int, mirrored: bool) -> float:
    u = float(box[0] + box[2] * 0.5)
    if mirrored:
        u = float(width - 1) - u
    return u


def _face_bearing_rad(u: float) -> float:
    bearing = math.pi / 2.0 + math.atan2(u - _CX, _FX)
    return min(math.pi, max(0.0, bearing))
