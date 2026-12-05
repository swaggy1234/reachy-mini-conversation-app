"""Sound-to-face association and deliberate group gaze selection.

GroupAttention is the single social target chooser. It outputs a preferred
track id (and debug snapshot) for moves.update_tracking_faces — never motors.

Set REACHY_MINI_SOCIAL_ATTENTION=0 to restore the legacy choose() behavior.
"""

from __future__ import annotations

import math
import os
import time
import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import Iterable, Literal

import numpy as np
import requests

from reachy_mini import ReachyMini


logger = logging.getLogger(__name__)

ConversationState = Literal[
    "IDLE",
    "GREETING",
    "LISTENING",
    "THINKING",
    "SPEAKING",
    "TURN_YIELDING",
]

# Initial configurable timings (seconds).
MIN_DWELL_S = 1.2
SPEAKER_INTERRUPT_DWELL_S = 0.35
ANTI_OSCILLATION_S = 2.0
GREETING_GLANCE_S = 0.85
TURN_YIELD_S = 1.0
TARGET_LOSS_GRACE_S = 0.8  # social memory only; does not refresh motor aims
GROUP_SCAN_DWELL_S = 3.0
SPEAKER_STICKY_S = 0.7  # legacy DoA sticky used by people.py memory path


def social_attention_enabled() -> bool:
    """Return True unless REACHY_MINI_SOCIAL_ATTENTION explicitly disables the controller."""
    raw = os.environ.get("REACHY_MINI_SOCIAL_ATTENTION", "1").strip().lower()
    return raw not in {"0", "false", "off", "no"}


@dataclass(frozen=True)
class AttentionSnapshot:
    """Debug / preview view of the social attention controller."""

    state: ConversationState
    speaker_id: int | None
    addressee_id: int | None
    gaze_target_id: int | None
    reason: str
    target_confidence: float
    last_target_change: float
    visible_person_ids: tuple[int, ...]
    audience: str
    legacy: bool = False


class SoundDirectionReader:
    """Read microphone direction in world coordinates without commanding motion.

    Phase A: reads the process-local shared DoA cache (no second HTTP poller).
    Only LIVE observations with ``speech_detected`` produce a yaw — STALE /
    UNAVAILABLE / silence never trigger an attention switch.
    """

    def __init__(self, robot: ReachyMini) -> None:
        """Attach to the shared DoA service for this robot's daemon URL."""
        from reachy_mini_conversation_app.attention.doa_observation_service import (
            get_shared_doa_service,
        )

        self.robot = robot
        self.url = f"http://{robot.client.host}:{robot.client.port}/api/state/doa"
        # Kept for test compatibility; network I/O is owned by SharedDoAService.
        self.client = requests.Session()
        self.last_error_at = -60.0
        self._service = get_shared_doa_service(self.url)
        self._service.acquire()
        self._closed = False

    def __call__(self) -> float | None:
        """Return a world yaw only when LIVE DoA reports speech."""
        try:
            obs = self._service.snapshot()
            if obs.status != "LIVE":
                if obs.last_error and (time.monotonic() - self.last_error_at >= 30):
                    logger.warning("Sound direction unavailable: %s", obs.last_error)
                    self.last_error_at = time.monotonic()
                return None
            if not obs.speech_detected or obs.angle_rad is None:
                return None
            angle = float(obs.angle_rad)
            if not math.isfinite(angle):
                return None
            direction = self.robot.get_current_head_pose()[:3, :3] @ np.array(
                [math.sin(angle), math.cos(angle), 0.0]
            )
            return math.atan2(float(direction[1]), float(direction[0]))
        except (ValueError, KeyError, TypeError, RuntimeError) as exc:
            now = time.monotonic()
            if now - self.last_error_at >= 30:
                logger.warning("Sound direction unavailable: %s", exc)
                self.last_error_at = now
            return None

    def close(self) -> None:
        """Release the shared-service ref after the polling worker stops."""
        if self._closed:
            return
        self._closed = True
        try:
            self._service.release()
        except Exception:
            pass
        self.client.close()


class GroupAttention:
    """Select an unambiguous speaker or scan visible faces with a dwell period.

    When social attention is enabled, also maintains conversation states and
    separate speaker / addressee / gaze track ids.
    """

    def __init__(self) -> None:
        """Initialize sound consensus and a left-to-right gaze sequence."""
        self.sound_votes: deque[tuple[float, int]] = deque()
        self.speaker: int | None = None
        self.speaker_at = 0.0
        self.target: int | None = None
        self.target_since = 0.0
        self.direction = 1

        self._lock = threading.RLock()
        self._legacy = not social_attention_enabled()
        self._group_sweep = os.getenv("REACHY_MINI_GROUP_SWEEP", "0").strip().lower() in {"1", "true", "on", "yes"}
        self._state: ConversationState = "IDLE"
        self._addressee_id: int | None = None
        self._speaker_id: int | None = None
        self._gaze_target_id: int | None = None
        self._target_confidence = 0.0
        self._last_target_change = 0.0
        self._reason = "init"
        self._visible_ids: tuple[int, ...] = ()
        self._audience = "speaker"
        self._pending_greeting: int | None = None
        self._greeting_return_id: int | None = None
        self._greeting_until = 0.0
        self._yield_until = 0.0
        self._prev_targets: deque[tuple[float, int]] = deque(maxlen=8)
        self._lost_preferred_at: float | None = None
        self._remembered_preferred: int | None = None
        self._seen_tracks: set[int] = set()
        if self._legacy:
            logger.info("Social attention OFF — legacy GroupAttention.choose()")
        else:
            logger.info("Social attention ON — six-state gaze controller")

    @property
    def legacy_mode(self) -> bool:
        """True when REACHY_MINI_SOCIAL_ATTENTION disabled the new controller."""
        return self._legacy

    def snapshot(self) -> AttentionSnapshot:
        """Thread-safe copy of the current attention debug fields."""
        with self._lock:
            return AttentionSnapshot(
                state=self._state if not self._legacy else "IDLE",
                speaker_id=self._speaker_id if not self._legacy else self.speaker,
                addressee_id=self._addressee_id if not self._legacy else self.target,
                gaze_target_id=self._gaze_target_id if not self._legacy else self.target,
                reason=self._reason if not self._legacy else "legacy_choose",
                target_confidence=self._target_confidence if not self._legacy else (1.0 if self.speaker else 0.0),
                last_target_change=self._last_target_change if not self._legacy else self.target_since,
                visible_person_ids=self._visible_ids,
                audience=self._audience,
                legacy=self._legacy,
            )

    def observe(self, bearings: list[tuple[int, float]], sound_yaw: float | None, now: float) -> int | None:
        """Require repeated, separated direction matches before selecting a face."""
        ranked = (
            sorted(
                (abs(math.atan2(math.sin(yaw - sound_yaw), math.cos(yaw - sound_yaw))), person)
                for person, yaw in bearings
            )
            if sound_yaw is not None
            else []
        )
        if (
            not ranked
            or ranked[0][0] > math.radians(15)
            or (len(ranked) > 1 and ranked[1][0] - ranked[0][0] < math.radians(8))
        ):
            self.sound_votes.clear()
            return None
        person = ranked[0][1]
        self.sound_votes.append((now, person))
        while self.sound_votes and now - self.sound_votes[0][0] > 0.5:
            self.sound_votes.popleft()
        recent = list(self.sound_votes)[-3:]
        if len(recent) == 3 and all(vote == person for _, vote in recent):
            with self._lock:
                self.speaker, self.speaker_at = person, now
                if not self._legacy:
                    self._speaker_id = person
                    self._target_confidence = max(self._target_confidence, 0.85)
                    if self._state in {"LISTENING", "IDLE", "THINKING", "TURN_YIELDING"}:
                        self._set_addressee(person, now, reason="doa_speaker", confidence=0.85)
            return person
        return None

    def on_user_speech_started(self, now: float | None = None) -> None:
        """Realtime: user VAD speech started (may interrupt assistant)."""
        if self._legacy:
            return
        stamp = time.monotonic() if now is None else now
        with self._lock:
            self._yield_until = 0.0
            # Defer greeting glances during active speech.
            if self._state == "GREETING":
                self._finish_greeting(stamp, deferred=True)
            self._set_state("LISTENING", stamp, "user_speech_started")

    def on_user_speech_stopped(self, now: float | None = None) -> None:
        """Realtime: user VAD speech stopped — hold addressee while thinking."""
        if self._legacy:
            return
        stamp = time.monotonic() if now is None else now
        with self._lock:
            if self._state == "LISTENING":
                self._set_state("THINKING", stamp, "user_speech_stopped")

    def on_assistant_response_started(self, now: float | None = None) -> None:
        """Realtime: response.created — Reachy begins a turn."""
        if self._legacy:
            return
        stamp = time.monotonic() if now is None else now
        with self._lock:
            self._yield_until = 0.0
            if self._state == "GREETING":
                self._finish_greeting(stamp, deferred=True)
            self._set_state("SPEAKING", stamp, "response_created")

    def on_assistant_audio_done(self, now: float | None = None) -> None:
        """Realtime: response.output_audio.done — audio finished (preferred end event)."""
        if self._legacy:
            return
        stamp = time.monotonic() if now is None else now
        with self._lock:
            self._yield_until = stamp + TURN_YIELD_S
            self._set_state("TURN_YIELDING", stamp, "output_audio_done")
            yield_target = self._speaker_id if self._speaker_id is not None else self._addressee_id
            if yield_target is not None:
                self._propose_gaze(yield_target, stamp, reason="turn_yield", confidence=0.7, force=True)

    def on_response_cancelled(self, now: float | None = None) -> None:
        """Realtime: user interrupted / response cleared mid-turn."""
        if self._legacy:
            return
        stamp = time.monotonic() if now is None else now
        with self._lock:
            self._yield_until = 0.0
            self._set_state("LISTENING", stamp, "response_interrupted")

    def set_audience(self, audience: str, *, addressee_track_id: int | None = None) -> None:
        """Tool / PeopleGaze: group, speaker, or a named person's current track id."""
        clean = audience.strip() if audience else "speaker"
        with self._lock:
            self._audience = clean
            if self._legacy:
                return
            if clean == "group":
                self._reason = "audience_group"
                return
            if clean == "speaker":
                if self._speaker_id is not None:
                    self._set_addressee(self._speaker_id, time.monotonic(), reason="audience_speaker", confidence=0.8)
                return
            if addressee_track_id is not None:
                self._set_addressee(
                    addressee_track_id,
                    time.monotonic(),
                    reason=f"audience_name:{clean}",
                    confidence=0.9,
                )

    def set_reliable_speaker(self, track_id: int | None, *, confidence: float, now: float | None = None) -> None:
        """Publish a reliably attributed speaker track (voice / DoA), or clear if unknown."""
        if self._legacy:
            return
        stamp = time.monotonic() if now is None else now
        with self._lock:
            if track_id is None:
                # Uncertain: keep addressee; clear only the speaker claim.
                self._speaker_id = None
                self._target_confidence = min(self._target_confidence, 0.4)
                self._reason = "speaker_unknown"
                return
            self._speaker_id = track_id
            self.speaker, self.speaker_at = track_id, stamp
            self._target_confidence = max(0.0, min(1.0, float(confidence)))
            if self._state in {"LISTENING", "IDLE", "THINKING", "TURN_YIELDING"}:
                self._set_addressee(track_id, stamp, reason="reliable_speaker", confidence=self._target_confidence)

    def note_arrivals(self, track_ids: Iterable[int], now: float | None = None) -> None:
        """Queue a brief greeting glance for newly appeared track ids (deferred if speaking)."""
        if self._legacy:
            return
        stamp = time.monotonic() if now is None else now
        with self._lock:
            for track_id in track_ids:
                if track_id in self._seen_tracks:
                    continue
                self._seen_tracks.add(track_id)
                if self._state in {"LISTENING", "SPEAKING", "THINKING", "TURN_YIELDING"}:
                    self._pending_greeting = track_id
                    self._reason = "greeting_deferred"
                    continue
                self._start_greeting(track_id, stamp)

    def remembering_lost_target(self, now: float | None = None) -> bool:
        """True while social grace remembers a preferred id that is briefly missing."""
        stamp = time.monotonic() if now is None else now
        with self._lock:
            if self._legacy or self._lost_preferred_at is None or self._remembered_preferred is None:
                return False
            return stamp - self._lost_preferred_at <= TARGET_LOSS_GRACE_S

    def choose(
        self,
        ordered_ids: list[int],
        now: float,
        *,
        responding: bool,
        speaker: int | None,
        audience: str | None = None,
        addressee_track_id: int | None = None,
    ) -> int | None:
        """Follow a speaker, otherwise visit each visible face slowly while addressing the group."""
        if self._legacy:
            return self._legacy_choose(ordered_ids, now, responding=responding, speaker=speaker)

        with self._lock:
            if audience is not None:
                self._audience = audience
                if audience not in {"group", "speaker"} and addressee_track_id is not None:
                    self._set_addressee(addressee_track_id, now, reason="choose_audience", confidence=0.85)
            self._visible_ids = tuple(ordered_ids)
            self._expire_ephemeral(now)

            if not ordered_ids:
                if self._gaze_target_id is not None:
                    if self._lost_preferred_at is None:
                        self._lost_preferred_at = now
                        self._remembered_preferred = self._gaze_target_id
                    elif now - self._lost_preferred_at > TARGET_LOSS_GRACE_S:
                        self._clear_gaze(now, reason="all_faces_lost")
                self.target = self._gaze_target_id
                return self._gaze_target_id

            # Keep social memory of preferred during brief gaps; do not invent a new one.
            if (
                self._gaze_target_id is not None
                and self._gaze_target_id not in ordered_ids
            ):
                if self._lost_preferred_at is None:
                    self._lost_preferred_at = now
                    self._remembered_preferred = self._gaze_target_id
                if now - (self._lost_preferred_at or now) <= TARGET_LOSS_GRACE_S:
                    self.target = self._gaze_target_id
                    self._reason = "target_loss_grace"
                    return self._gaze_target_id
                # Grace expired: fall through to reselect among visible.
                self._lost_preferred_at = None
                self._remembered_preferred = None
            else:
                self._lost_preferred_at = None
                self._remembered_preferred = None

            # Legacy speaker arg still informs when events have not set speaker yet.
            if speaker is not None and speaker in ordered_ids:
                self._speaker_id = speaker
                self.speaker, self.speaker_at = speaker, now

            if responding and self._state not in {"SPEAKING", "GREETING"}:
                # people.py may still flip _responding without event hooks in tests.
                self._set_state("SPEAKING", now, "responding_flag")

            return self._select_locked(ordered_ids, now)

    def _legacy_choose(
        self, ordered_ids: list[int], now: float, *, responding: bool, speaker: int | None
    ) -> int | None:
        """Original left-to-right group gaze used when social attention is disabled."""
        if not ordered_ids:
            self.target = None
            return None
        if speaker in ordered_ids:
            self.target = speaker
            self.target_since = now
        elif self.target not in ordered_ids:
            self.target = ordered_ids[0]
            self.target_since = now
        elif (
            self._group_sweep
            and responding
            and len(ordered_ids) > 1
            and now - self.target_since >= GROUP_SCAN_DWELL_S
        ):
            index = ordered_ids.index(self.target) + self.direction
            if not 0 <= index < len(ordered_ids):
                self.direction *= -1
                index = ordered_ids.index(self.target) + self.direction
            self.target = ordered_ids[index]
            self.target_since = now
        return self.target

    def _select_locked(self, ordered_ids: list[int], now: float) -> int | None:
        state = self._state
        audience = self._audience

        if state == "GREETING" and self._pending_greeting is not None and self._pending_greeting in ordered_ids:
            self._propose_gaze(self._pending_greeting, now, reason="greeting_glance", confidence=0.6, force=True)
            self.target = self._gaze_target_id
            return self._gaze_target_id

        if state == "LISTENING":
            if self._speaker_id in ordered_ids:
                self._propose_gaze(
                    self._speaker_id,
                    now,
                    reason="listening_speaker",
                    confidence=max(self._target_confidence, 0.8),
                    allow_early_speaker=True,
                )
            elif self._addressee_id in ordered_ids:
                self._propose_gaze(self._addressee_id, now, reason="listening_hold_addressee", confidence=0.55)
            else:
                self._hold_or_seed(ordered_ids, now, reason="listening_uncertain")
            self.target = self._gaze_target_id
            return self._gaze_target_id

        if state == "THINKING":
            if self._addressee_id in ordered_ids:
                self._propose_gaze(self._addressee_id, now, reason="thinking_hold", confidence=0.6, force=True)
            else:
                self._hold_or_seed(ordered_ids, now, reason="thinking_no_addressee")
            self.target = self._gaze_target_id
            return self._gaze_target_id

        if state == "SPEAKING":
            if audience == "group":
                if self._group_sweep:
                    self._group_scan(ordered_ids, now)
                else:
                    self._hold_or_seed(ordered_ids, now, reason="speaking_to_group")
            else:
                recipient = self._addressee_id
                if audience == "speaker" and self._speaker_id in ordered_ids:
                    recipient = self._speaker_id
                    self._set_addressee(self._speaker_id, now, reason="speaking_to_speaker", confidence=0.85)
                if recipient in ordered_ids:
                    self._propose_gaze(recipient, now, reason="speaking_recipient", confidence=0.9, force=True)
                else:
                    self._hold_or_seed(ordered_ids, now, reason="speaking_missing_recipient")
            self.target = self._gaze_target_id
            return self._gaze_target_id

        if state == "TURN_YIELDING":
            yield_target = self._speaker_id if self._speaker_id in ordered_ids else self._addressee_id
            if yield_target in ordered_ids:
                self._propose_gaze(yield_target, now, reason="turn_yielding", confidence=0.75, force=True)
            else:
                self._hold_or_seed(ordered_ids, now, reason="yield_missing")
            self.target = self._gaze_target_id
            return self._gaze_target_id

        # IDLE: always hold one face (never sweep). Group scanning is SPEAKING-only.
        if self._addressee_id in ordered_ids:
            self._propose_gaze(self._addressee_id, now, reason="idle_hold_addressee", confidence=0.5)
        elif self._speaker_id in ordered_ids:
            self._propose_gaze(self._speaker_id, now, reason="idle_speaker", confidence=0.55)
        else:
            self._hold_or_seed(ordered_ids, now, reason="idle_seed")
        self.target = self._gaze_target_id
        return self._gaze_target_id

    def _group_scan(self, ordered_ids: list[int], now: float) -> None:
        if not ordered_ids:
            return
        if self._gaze_target_id not in ordered_ids:
            self._propose_gaze(ordered_ids[0], now, reason="group_scan_seed", confidence=0.4, force=True)
            self.target_since = now
            return
        if now - self.target_since < GROUP_SCAN_DWELL_S:
            self._reason = "group_scan_dwell"
            return
        if len(ordered_ids) == 1:
            return
        index = ordered_ids.index(self._gaze_target_id) + self.direction
        if not 0 <= index < len(ordered_ids):
            self.direction *= -1
            index = ordered_ids.index(self._gaze_target_id) + self.direction
        self._propose_gaze(ordered_ids[index], now, reason="group_scan_step", confidence=0.45, force=True)
        self.target_since = now

    def _hold_or_seed(self, ordered_ids: list[int], now: float, *, reason: str) -> None:
        """Keep current gaze if still visible; otherwise seed without guessing a speaker."""
        if self._gaze_target_id in ordered_ids:
            self._reason = reason + "_hold"
            return
        # Prefer prior addressee among visible; never invent via "largest face".
        if self._addressee_id in ordered_ids:
            self._propose_gaze(self._addressee_id, now, reason=reason + "_addressee", confidence=0.45, force=True)
            return
        # Stable left-most seed for empty context (ordered by x from caller).
        self._propose_gaze(ordered_ids[0], now, reason=reason + "_seed", confidence=0.3, force=True)
        if self._addressee_id is None:
            self._addressee_id = ordered_ids[0]

    def _start_greeting(self, track_id: int, now: float) -> None:
        self._greeting_return_id = self._addressee_id if self._addressee_id != track_id else self._gaze_target_id
        self._pending_greeting = track_id
        self._greeting_until = now + GREETING_GLANCE_S
        self._set_state("GREETING", now, "arrival")
        self._propose_gaze(track_id, now, reason="greeting_start", confidence=0.55, force=True)

    def _finish_greeting(self, now: float, *, deferred: bool) -> None:
        ret = self._greeting_return_id
        self._pending_greeting = None
        self._greeting_until = 0.0
        self._greeting_return_id = None
        if deferred:
            self._reason = "greeting_cancelled_for_speech"
        elif ret is not None:
            self._set_addressee(ret, now, reason="greeting_return", confidence=0.6)
            self._propose_gaze(ret, now, reason="greeting_return", confidence=0.6, force=True)
        if self._state == "GREETING":
            self._set_state("IDLE", now, "greeting_done")

    def _expire_ephemeral(self, now: float) -> None:
        if self._state == "GREETING" and self._greeting_until and now >= self._greeting_until:
            self._finish_greeting(now, deferred=False)
        if self._state == "TURN_YIELDING" and self._yield_until and now >= self._yield_until:
            self._set_state("IDLE", now, "yield_done")
        # Start a deferred greeting when conversation is idle again.
        if self._state == "IDLE" and self._pending_greeting is not None:
            pending = self._pending_greeting
            if pending in self._visible_ids:
                self._start_greeting(pending, now)

    def _set_state(self, state: ConversationState, now: float, reason: str) -> None:
        if self._state != state:
            logger.debug("Attention state %s → %s (%s)", self._state, state, reason)
        self._state = state
        self._reason = reason

    def _set_addressee(self, track_id: int, now: float, *, reason: str, confidence: float) -> None:
        self._addressee_id = track_id
        self._target_confidence = max(self._target_confidence, confidence)
        self._reason = reason

    def _clear_gaze(self, now: float, *, reason: str) -> None:
        self._gaze_target_id = None
        self.target = None
        self._lost_preferred_at = None
        self._remembered_preferred = None
        self._reason = reason
        self._last_target_change = now

    def _propose_gaze(
        self,
        track_id: int | None,
        now: float,
        *,
        reason: str,
        confidence: float,
        force: bool = False,
        allow_early_speaker: bool = False,
    ) -> None:
        if track_id is None:
            return
        current = self._gaze_target_id
        if current == track_id:
            self._reason = reason
            self._target_confidence = max(self._target_confidence, confidence)
            return

        dwell = now - self._last_target_change if self._last_target_change else MIN_DWELL_S
        if not force and current is not None:
            min_dwell = SPEAKER_INTERRUPT_DWELL_S if allow_early_speaker and confidence >= 0.8 else MIN_DWELL_S
            if dwell < min_dwell:
                self._reason = f"dwell_block:{reason}"
                return
            # Anti oscillation A-B-A within 2s unless strong speaker evidence.
            if not (allow_early_speaker and confidence >= 0.8):
                for stamp, prev in self._prev_targets:
                    if now - stamp > ANTI_OSCILLATION_S:
                        continue
                    if prev == track_id and current != track_id:
                        # Would return to a recent target after leaving it — block.
                        recent_other = any(
                            other != track_id and now - other_stamp <= ANTI_OSCILLATION_S
                            for other_stamp, other in self._prev_targets
                        )
                        if recent_other:
                            self._reason = f"anti_oscillation:{reason}"
                            return

        if current is not None:
            self._prev_targets.append((now, current))
        self._gaze_target_id = track_id
        self.target = track_id
        self.target_since = now
        self._last_target_change = now
        self._target_confidence = confidence
        self._reason = reason
        self._lost_preferred_at = None
        self._remembered_preferred = None
