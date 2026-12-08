"""Wake-phrase → speech-interval DoA → attention proposal (dry-run by default).

Reuses SharedDoAService history + existing face tracks.
Enable observation/logging with ``REACHY_MINI_VOICE_ATTENTION=1``.

Physical head orientation is separately gated by
``REACHY_MINI_VOICE_ORIENT_MOTORS`` (default off). This module does not import
MovementManager — ``PeopleGaze`` applies approved events when that flag is on.

Localization (DoA bearing) is intentionally separate from speaker identity /
voice embeddings. Keep that seam for later opt-in speaker memory; do not treat
"who spoke" as a substitute for "where sound came from."

Transcripts may arrive after speech ends — correlate against buffered DoA samples
from the utterance interval, not only the latest DoA age at arrival time.
"""

from __future__ import annotations
import os
import re
import math
import time
import logging
from typing import Any, Literal, cast
from dataclasses import field, asdict, dataclass

from reachy_mini_conversation_app.attention.doa_history import (
    get_doa_history,
    correlate_doa_for_speech_interval,
)
from reachy_mini_conversation_app.attention.doa_geometry import (
    doa_bin,
    doa_degrees,
    proposed_gaze_payload,
)


logger = logging.getLogger(__name__)

TargetKind = Literal["visible_face", "offscreen_voice", "none"]


def voice_attention_enabled() -> bool:
    """Return True when ``REACHY_MINI_VOICE_ATTENTION`` is set to a truthy value (default off)."""
    raw = os.environ.get("REACHY_MINI_VOICE_ATTENTION", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def voice_orient_motors_enabled() -> bool:
    """Physical voice turns — default OFF until explicit calibration approval."""
    raw = os.environ.get("REACHY_MINI_VOICE_ORIENT_MOTORS", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


# Explicit STT aliases for the robot name (conservative; not broad fuzzy matching).
# "richie" is only accepted inside an address phrase (Hey/Hi/Hello …) so casual
# uses of the name "Richie" do not wake the robot.
# Operator decision (2026-12-06): accept every rendering of "Hey/Hi Reachy" the STT produces.
# Many entries were observed in live transcripts ("Hey Ricky", "Hey RG", "Hey Luigi", "her reggie").
_ROBOT_NAME_ALIASES = (
    "reachy",
    "reachie",
    "reechy",
    "reechie",
    "reachee",
    "reachi",
    "reachey",
    "reach e",
    "riachi",
    "rechi",
    "rachi",
    "retchy",
    "roachy",
    "richie",
    "ritchie",
    "richy",
    "richey",
    "ritchy",
    "richi",
    "ritchi",
    "ricky",
    "rickie",
    "rikki",
    "ricki",
    "ricci",
    "reggie",
    "reggi",
    "regi",
    "reg",
    "rg",
    "r g",
    "rishi",
    "ruchi",
    "luigi",
    "lu jing",
    "lujing",
)
# Any "r + vowel(s) + (t)ch + ending" name after a greeting (Rachie, Reechy, Ritchie, Roachy, Ruchie ...).
_ROBOT_NAME_PATTERN = r"r[aeiouy]{1,3}t?ch(?:ie|ee|ey|y|i|e)"
_ROBOT_NAME_RE = (
    "(?:"
    + "|".join(re.escape(a) for a in sorted(set(_ROBOT_NAME_ALIASES), key=len, reverse=True))
    + "|"
    + _ROBOT_NAME_PATTERN
    + ")"
)
# Greeting renderings ("hey" is often transcribed as "hay", "a", "her", "okay").
_GREETING_RE = r"(?:hey|hay|hei|heh|hey there|hi|hiya|hello|hallo|helo|yo|oi|ey|eh|a|her|okay|ok)"
# Bare robot name without "Richie" (too common as a person name) — a weaker name-only match.
_BARE_ROBOT_NAME_RE = r"(?:reachy|riachi|reachie|reechy)"
# Whole utterances that are garbled "Hey Reachy" / "Reachy" (only when that is all that was said).
_WHOLE_UTTERANCE_WAKES = frozenset(
    {
        "reachy",
        "richie",
        "ritchie",
        "ricky",
        "reggie",
        "rg",
        "reachie",
        "reechy",
        "riachi",
        "harry g",
        "harry gee",
        "harry ji",
        "hairy g",
        "harry chi",
        "hairy chi",
        "every g",
        "every gee",
        "perry chi",
        "perry g",
        "her reggie",
        "her richie",
        "here richie",
        "energy",
        "hurry g",
        "hurry chi",
        "黑人机",
        "嘿瑞奇",
        "嘿里奇",
        "嘿 reachy",
        "嘿 richie",
    }
)


def strip_wake_prefix(text: str) -> str | None:
    """Return what follows a leading wake phrase ("" for a bare wake), or None without one."""
    stripped = (text or "").strip()
    if _whole_utterance_wake(stripped):
        return ""
    sep = r"[\s,!.?–—-]*"
    match = (
        re.match(rf"^{_GREETING_RE}[\s,!.]+{_ROBOT_NAME_RE}\b{sep}", stripped, re.IGNORECASE)
        or re.match(_VOCATIVE, stripped, re.IGNORECASE)
        or re.match(rf"^hey\b{sep}", stripped, re.IGNORECASE)
    )
    return None if match is None else stripped[match.end() :].strip()


# Strong: clear address phrases. Name-only: bare Reachy/Riachi (not Richie).
# Context: short greetings only when idle.
# Direct address with the name first: "Richie, look who's here." (live 16:15:41). STT marks the vocative
# with a comma; "Richie is my friend" has none and stays ordinary speech.
_VOCATIVE = rf"^\s*{_ROBOT_NAME_RE}\s*[,!][\s,!.]*"
_STRONG = (
    rf"\b{_GREETING_RE}[\s,!.]+{_ROBOT_NAME_RE}\b",
    _VOCATIVE,
)


def _utterance_key(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+|[一-鿿]+", (text or "").casefold().replace("'", "")))


def _whole_utterance_wake(text: str) -> bool:
    return _utterance_key(text) in _WHOLE_UTTERANCE_WAKES


_NAME_ONLY = (rf"\b{_BARE_ROBOT_NAME_RE}\b",)
_CONTEXT = (r"^\s*(?:hi|hello|hey)[.!?]*\s*$",)


_SHORT_UTTERANCE_WORDS = 3


def short_utterance_wake_enabled() -> bool:
    """Accept any short utterance (<= 3 words) as the wake while Follow Voice is listening."""
    raw = os.environ.get("REACHY_MINI_WAKE_SHORT_UTTERANCE", "0").strip().lower()
    return raw in {"1", "true", "yes", "on"}


def is_wake_phrase(text: str) -> bool:
    """Return True only for an explicit "Hey Reachy" address phrase (or a verified STT alias)."""
    lower = re.sub(r"\s+", " ", re.sub(r"[‘’´`]", "'", text or "")).strip().lower()
    return _whole_utterance_wake(text) or any(re.search(pat, lower, flags=re.IGNORECASE) for pat in _STRONG)


@dataclass(frozen=True)
class PhraseMatch:
    """A matched wake phrase, its strength tier and the pattern that matched."""

    phrase: str
    strength: Literal["strong", "name_only", "context"]
    pattern: str


def match_attention_phrase(text: str) -> PhraseMatch | None:
    """Phrase-aware wake matching (not naive substring).

    Prefers ``Hey/Hi/Hello Reachy`` (and verified STT aliases including
    ``Hey Richie``). Bare ``Richie`` alone does **not** wake. Bare
    ``Reachy``/``Riachi`` remain a weaker ``name_only`` match.
    """
    raw = (text or "").strip()
    if not raw:
        return None
    # Normalize curly quotes / spacing; keep words.
    normalized = re.sub(r"[‘’´`]", "'", raw)
    normalized = re.sub(r"\s+", " ", normalized).strip()
    lower = normalized.lower()
    if _whole_utterance_wake(normalized):
        return PhraseMatch(phrase=lower, strength="strong", pattern="whole_utterance_alias")
    for pat in _STRONG:
        m = re.search(pat, lower, flags=re.IGNORECASE)
        if m:
            return PhraseMatch(phrase=m.group(0), strength="strong", pattern=pat)
    for pat in _NAME_ONLY:
        m = re.search(pat, lower, flags=re.IGNORECASE)
        if m:
            return PhraseMatch(phrase=m.group(0), strength="name_only", pattern=pat)
    if short_utterance_wake_enabled() and 1 <= len(re.findall(r"[a-z']+", lower)) <= _SHORT_UTTERANCE_WORDS:
        # STT often mangles a lone "Hey Reachy" ("Perry Chi", "Here you go"); a short call-out while
        # listening counts as the wake. Redirects during gaze tracking still need is_wake_phrase().
        return PhraseMatch(phrase=normalized, strength="strong", pattern="short_utterance")
    for pat in _CONTEXT:
        m = re.search(pat, lower, flags=re.IGNORECASE)
        if m:
            return PhraseMatch(phrase=m.group(0), strength="context", pattern=pat)
    if os.environ.get("REACHY_MINI_WAKE_ANY_SPEECH", "0").strip().lower() in {"1", "true", "yes", "on"} and re.search(
        r"\w",
        lower,
    ):
        # Operator-selected demo mode: any recognized utterance acts as the wake phrase.
        return PhraseMatch(phrase=normalized, strength="strong", pattern="any_speech")
    return None


@dataclass
class VoiceAttentionEvent:
    """One voice-attention decision: transcript, correlated DoA and proposed target."""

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
    correlation_reason: str | None = None
    transcript_lag_s: float | None = None
    speech_interval_start_mono: float | None = None
    speech_interval_end_mono: float | None = None
    doa_sample_count: int | None = None
    speech_sample_count: int | None = None
    doa_angle_span_rad: float | None = None

    def as_dict(self) -> dict[str, Any]:
        """Return the event as a plain dict."""
        return asdict(self)


@dataclass
class VoiceAttentionState:
    """Mutable bridge state: last event, speech interval marks and recent events."""

    last_event: VoiceAttentionEvent | None = None
    last_speech_angle_rad: float | None = None
    last_speech_angle_at: float = 0.0
    suppress_until: float = 0.0
    speech_start_mono: float | None = None
    speech_end_mono: float | None = None
    last_transcript: str | None = None
    last_wake_phrase: str | None = None
    events: list[dict[str, Any]] = field(default_factory=list)

    def snapshot(self) -> dict[str, Any]:
        """Return a dashboard-friendly dict of flags, last event, speech marks and the 12 latest events."""
        motors_on = voice_orient_motors_enabled()
        return {
            "enabled": voice_attention_enabled(),
            "orient_motors_enabled": motors_on,
            "last_event": None if self.last_event is None else self.last_event.as_dict(),
            "last_speech_angle_rad": self.last_speech_angle_rad,
            "last_speech_angle_deg": doa_degrees(self.last_speech_angle_rad),
            "last_speech_age_s": (
                None if self.last_speech_angle_rad is None else max(0.0, time.monotonic() - self.last_speech_angle_at)
            ),
            "last_transcript": self.last_transcript,
            "last_wake_phrase": self.last_wake_phrase,
            "speech_start_mono": self.speech_start_mono,
            "speech_end_mono": self.speech_end_mono,
            "events": list(self.events[-12:]),
            "motors": "orient_armed" if motors_on else "off",
            "note": (
                "Voice localization (DoA) is separate from speaker identity. "
                "Daemon DoA has no localization confidence field; "
                "speech_detected is the firmware speech flag. "
                "DoA is correlated to the speech interval, not transcript arrival alone. "
                "Physical turns require REACHY_MINI_VOICE_ORIENT_MOTORS=1."
            ),
        }


class VoiceAttentionBridge:
    """Correlate a transcript with DoA samples from the same speech interval."""

    def __init__(self, *, suppress_s: float = 2.5, max_doa_age_s: float = 0.75) -> None:
        """Set the post-wake suppression window and the legacy max DoA age for instant observations."""
        self.suppress_s = suppress_s
        # Legacy gate for instantaneous LIVE+speech observations (kept as fallback).
        self.max_doa_age_s = max_doa_age_s
        self.state = VoiceAttentionState()

    def mark_speech_started(self, now: float | None = None) -> None:
        """Record the VAD speech start (now by default) and clear the end mark."""
        now = time.monotonic() if now is None else float(now)
        self.state.speech_start_mono = now
        self.state.speech_end_mono = None

    def mark_speech_stopped(self, now: float | None = None) -> None:
        """Record the VAD speech end (now by default), backfilling a missing start."""
        now = time.monotonic() if now is None else float(now)
        self.state.speech_end_mono = now
        if self.state.speech_start_mono is None:
            self.state.speech_start_mono = now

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
        speech_start_mono: float | None = None,
        speech_end_mono: float | None = None,
        assistant_speaking: bool = False,
        assessed_world_yaw_rad: float | None = None,
        allow_unmatched_orientation: bool = False,
    ) -> VoiceAttentionEvent | None:
        """Build a dry-run attention event. Returns None if feature disabled."""
        now = time.monotonic() if now is None else float(now)
        self.state.last_transcript = (transcript or "").strip() or None
        if not voice_attention_enabled():
            return None
        match = match_attention_phrase(transcript)
        if match is None:
            return None
        if assistant_speaking:
            # Reachy's own speech / TTS window — do not treat as a wake.
            return None
        if match.strength == "context" and not idle:
            return None
        # Bare name without address is only accepted when idle (reduces chatter).
        if match.strength == "name_only" and not idle:
            return None
        if now < self.state.suppress_until:
            return None

        start = speech_start_mono if speech_start_mono is not None else self.state.speech_start_mono
        end = speech_end_mono if speech_end_mono is not None else self.state.speech_end_mono
        correlation = correlate_doa_for_speech_interval(
            get_doa_history(),
            speech_start_mono=start,
            speech_end_mono=end,
            transcript_mono=now,
            # Wide delayed-transcript lookback only when VAD marked the utterance.
            require_vad_marks=False,
        )

        status = str(getattr(doa_obs, "status", "UNAVAILABLE") or "UNAVAILABLE")
        live_speech_flag = bool(getattr(doa_obs, "speech_detected", False)) and status == "LIVE"
        live_angle = getattr(doa_obs, "angle_rad", None) if status == "LIVE" else None
        age = float(getattr(doa_obs, "age_s", 0.0) or 0.0)

        correlated_ok = bool(correlation.get("ok"))
        correlated_angle = correlation.get("angle_rad")
        correlated_speech = bool(correlation.get("speech_detected"))
        weak = bool(correlation.get("weak")) or start is None or end is None

        arrival_only = False
        if correlated_ok and isinstance(correlated_angle, (int, float)) and math.isfinite(float(correlated_angle)):
            angle: float | None = float(correlated_angle)
            speech_flag = correlated_speech or (not weak and live_speech_flag)
            fresh = correlated_speech and not weak
            corr_reason = str(correlation.get("reason") or "correlated")
        else:
            # Fallback: instantaneous LIVE observation (legacy path).
            angle = float(live_angle) if isinstance(live_angle, (int, float)) else None
            speech_flag = live_speech_flag
            arrival_only = status == "LIVE" and speech_flag and angle is not None and age <= self.max_doa_age_s
            fresh = False
            corr_reason = str(correlation.get("reason") or "arrival_time_fallback")
            if arrival_only:
                corr_reason += ":arrival_only_diagnostic"

        if speech_flag and angle is not None:
            self.state.last_speech_angle_rad = float(angle)
            self.state.last_speech_angle_at = now

        # Include correlated (incl. weak) angles so proposed world yaw is available
        # for calibration / gated motors even when firmware speech_flag was sparse.
        gaze_speech = bool(speech_flag or (correlated_ok and angle is not None))
        gaze = proposed_gaze_payload(
            angle_rad=float(angle) if angle is not None else None,
            speech_detected=gaze_speech,
            status="LIVE" if (fresh or (correlated_ok and angle is not None)) else status,
            head_pose_4x4=head_pose_4x4,
        )

        world_yaw = (
            assessed_world_yaw_rad if assessed_world_yaw_rad is not None else gaze.get("proposed_world_yaw_rad")
        )
        visible = list(visible_track_ids or [])
        track_id = best_track_id if best_track_id in visible else None
        addressed = match.strength in {"strong", "name_only"}
        if fresh and track_id is not None:
            kind: TargetKind = "visible_face"
            reason = "wake_phrase+speech_interval_doa+visible_face"
            conf = 0.82 if match.strength == "strong" else 0.55
        elif fresh and (not visible or allow_unmatched_orientation):
            kind = "offscreen_voice"
            reason = "wake_phrase+speech_interval_doa+offscreen"
            conf = 0.75 if match.strength == "strong" else 0.45
            track_id = None
        elif addressed and correlated_ok and angle is not None and weak:
            kind = "offscreen_voice" if not visible else "visible_face"
            reason = "wake_phrase+weak_interval_doa"
            conf = 0.45 if match.strength == "strong" else 0.35
            if kind != "visible_face":
                track_id = None
        elif addressed and arrival_only and not visible:
            kind = "offscreen_voice"
            reason = "wake_phrase+weak_arrival_doa"
            conf = 0.25
        elif addressed and not fresh:
            kind = "none"
            reason = "wake_phrase_but_doa_stale_or_unrelated"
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
            doa_status=status if not fresh else "LIVE",
            doa_angle_rad=float(angle) if angle is not None else None,
            doa_angle_deg=doa_degrees(angle if isinstance(angle, (int, float)) else None),
            doa_bin=doa_bin(angle if isinstance(angle, (int, float)) else None),
            doa_age_s=age if status == "LIVE" else None,
            doa_fresh_for_speech=fresh,
            speech_detected_doa=bool(speech_flag),
            associated_track_id=track_id,
            target_kind=kind,
            proposed_world_yaw_rad=world_yaw if isinstance(world_yaw, float) else None,
            reason=reason,
            confidence=conf,
            correlation_reason=corr_reason,
            transcript_lag_s=(
                float(cast(float, correlation["transcript_lag_s"]))
                if isinstance(correlation.get("transcript_lag_s"), (int, float))
                else None
            ),
            speech_interval_start_mono=start,
            speech_interval_end_mono=end,
            doa_sample_count=int(cast(int, correlation.get("sample_count") or 0)),
            speech_sample_count=(
                int(cast(int, correlation["speech_sample_count"]))
                if isinstance(correlation.get("speech_sample_count"), int)
                else None
            ),
            doa_angle_span_rad=(
                float(cast(float, correlation["angle_span_rad"]))
                if isinstance(correlation.get("angle_span_rad"), (int, float))
                else None
            ),
        )
        self.state.last_event = event
        self.state.last_wake_phrase = match.phrase
        self.state.suppress_until = now + self.suppress_s
        self.state.events.append(event.as_dict())
        if len(self.state.events) > 40:
            self.state.events = self.state.events[-40:]
        logger.info(
            "VoiceAttention dry-run phrase=%r kind=%s doa=%s bin=%s track=%s reason=%s corr=%s",
            match.phrase,
            kind,
            None if angle is None else f"{float(angle):.3f}",
            event.doa_bin,
            track_id,
            reason,
            corr_reason,
        )
        return event
