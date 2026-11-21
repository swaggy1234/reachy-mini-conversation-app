"""Wake-phrase → fresh DoA → attention proposal (dry-run by default).

Reuses SharedDoAService + existing face tracks. Does **not** command motors.
Enable observation/logging with ``REACHY_MINI_VOICE_ATTENTION=1``.
Physical orientation remains gated separately (never on here).
"""

from __future__ import annotations

import logging
import math
import os
import re
import time
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from reachy_mini_conversation_app.attention.doa_geometry import (
    doa_bin,
    doa_degrees,
    proposed_gaze_payload,
)

logger = logging.getLogger(__name__)

TargetKind = Literal["visible_face", "offscreen_voice", "none"]


def voice_attention_enabled() -> bool:
    raw = os.environ.get("REACHY_MINI_VOICE_ATTENTION", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


# Strong: name-directed. Context: short greetings only when idle / no competing speech policy.
_STRONG = (
    r"\b(?:hey|hi|hello)\s+reachy\b",
    r"\breachy\b",
)
_CONTEXT = (
    r"^\s*(?:hi|hello|hey)[.!?]*\s*$",
)


@dataclass(frozen=True)
class PhraseMatch:
    phrase: str
    strength: Literal["strong", "context"]
    pattern: str


def match_attention_phrase(text: str) -> PhraseMatch | None:
    """Phrase-aware wake matching (not naive substring)."""
    raw = (text or "").strip()
    if not raw:
        return None
    # Normalize curly quotes / spacing; keep words.
    normalized = re.sub(r"[‘’´`]", "'", raw)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    lower = normalized.lower()
    for pat in _STRONG:
        m = re.search(pat, lower, flags=re.IGNORECASE)
        if m:
            return PhraseMatch(phrase=m.group(0), strength="strong", pattern=pat)
    for pat in _CONTEXT:
        m = re.search(pat, lower, flags=re.IGNORECASE)
        if m:
            return PhraseMatch(phrase=m.group(0), strength="context", pattern=pat)
    return None


@dataclass
class VoiceAttentionEvent:
    recognized_phrase: str | None
    strength: str | None
    transcript: str
    speech_timestamp_mono: float
    doa_status: str
    doa_angle_rad: float | None
    doa_angle_deg: float | None
    doa_bin: str
    doa_age_s: float | None
    doa_fresh_for_speech: bool
    speech_detected_doa: bool
    associated_track_id: int | None
    target_kind: TargetKind
    proposed_world_yaw_rad: float | None
    reason: str
    confidence: float
    localization_confidence: None = None  # daemon does not expose a genuine score
    source: str = "hf_realtime_transcript+shared_doa"

    def as_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class VoiceAttentionState:
    last_event: VoiceAttentionEvent | None = None
    last_speech_angle_rad: float | None = None
    last_speech_angle_at: float = 0.0
    suppress_until: float = 0.0
    events: list[dict[str, Any]] = field(default_factory=list)

    def snapshot(self) -> dict[str, Any]:
        return {
            "enabled": voice_attention_enabled(),
            "last_event": None if self.last_event is None else self.last_event.as_dict(),
            "last_speech_angle_rad": self.last_speech_angle_rad,
            "last_speech_angle_deg": doa_degrees(self.last_speech_angle_rad),
            "last_speech_age_s": (
                None
                if self.last_speech_angle_rad is None
                else max(0.0, time.monotonic() - self.last_speech_angle_at)
            ),
            "events": list(self.events[-12:]),
            "motors": "off",
            "note": (
                "Dry-run only. Daemon DoA has no localization confidence field; "
                "speech_detected is the firmware speech flag."
            ),
        }


class VoiceAttentionBridge:
    """Correlate a transcript with a simultaneous fresh DoA observation."""

    def __init__(self, *, suppress_s: float = 2.5, max_doa_age_s: float = 0.75) -> None:
        self.suppress_s = suppress_s
        self.max_doa_age_s = max_doa_age_s
        self.state = VoiceAttentionState()

    def observe_transcript(
        self,
        transcript: str,
        *,
        doa_obs: Any,
        visible_track_ids: list[int] | None = None,
        best_track_id: int | None = None,
        head_pose_4x4: Any | None = None,
        idle: bool = True,
        now: float | None = None,
    ) -> VoiceAttentionEvent | None:
        """Build a dry-run attention event. Returns None if feature disabled."""
        if not voice_attention_enabled():
            return None
        now = time.monotonic() if now is None else float(now)
        match = match_attention_phrase(transcript)
        if match is None:
            return None
        if match.strength == "context" and not idle:
            return None
        if now < self.state.suppress_until:
            return None

        status = str(getattr(doa_obs, "status", "UNAVAILABLE") or "UNAVAILABLE")
        speech_flag = bool(getattr(doa_obs, "speech_detected", False)) and status == "LIVE"
        angle = getattr(doa_obs, "angle_rad", None) if status == "LIVE" else None
        age = float(getattr(doa_obs, "age_s", 0.0) or 0.0)
        fresh = status == "LIVE" and speech_flag and angle is not None and age <= self.max_doa_age_s

        if speech_flag and angle is not None and status == "LIVE":
            self.state.last_speech_angle_rad = float(angle)
            self.state.last_speech_angle_at = now

        gaze = proposed_gaze_payload(
            angle_rad=float(angle) if angle is not None else None,
            speech_detected=speech_flag,
            status=status,
            head_pose_4x4=head_pose_4x4,
        )

        visible = list(visible_track_ids or [])
        track_id = best_track_id if best_track_id in visible else (visible[0] if len(visible) == 1 else None)
        if fresh and track_id is not None:
            kind: TargetKind = "visible_face"
            reason = "wake_phrase+fresh_doa+visible_face"
            conf = 0.82 if match.strength == "strong" else 0.55
        elif fresh and not visible:
            kind = "offscreen_voice"
            reason = "wake_phrase+fresh_doa+offscreen"
            conf = 0.75 if match.strength == "strong" else 0.45
            track_id = None
        elif match.strength == "strong" and not fresh:
            kind = "none"
            reason = "wake_phrase_but_doa_stale_or_silent"
            conf = 0.25
        else:
            kind = "none"
            reason = "insufficient_spatial_evidence"
            conf = 0.2

        event = VoiceAttentionEvent(
            recognized_phrase=match.phrase,
            strength=match.strength,
            transcript=transcript.strip(),
            speech_timestamp_mono=now,
            doa_status=status,
            doa_angle_rad=float(angle) if angle is not None else None,
            doa_angle_deg=doa_degrees(angle if isinstance(angle, (int, float)) else None),
            doa_bin=doa_bin(angle if isinstance(angle, (int, float)) else None),
            doa_age_s=age if status == "LIVE" else None,
            doa_fresh_for_speech=fresh,
            speech_detected_doa=speech_flag,
            associated_track_id=track_id,
            target_kind=kind,
            proposed_world_yaw_rad=gaze.get("proposed_world_yaw_rad"),  # type: ignore[arg-type]
            reason=reason,
            confidence=conf,
        )
        self.state.last_event = event
        self.state.suppress_until = now + self.suppress_s
        self.state.events.append(event.as_dict())
        if len(self.state.events) > 40:
            self.state.events = self.state.events[-40:]
        logger.info(
            "VoiceAttention dry-run phrase=%r kind=%s doa=%s bin=%s track=%s reason=%s",
            match.phrase,
            kind,
            None if angle is None else f"{float(angle):.3f}",
            event.doa_bin,
            track_id,
            reason,
        )
        return event
