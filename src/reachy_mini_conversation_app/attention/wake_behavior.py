"""Follow Voice state and the lifetime of one confirmed off-camera wake."""

import threading
from enum import Enum
from dataclasses import dataclass

from reachy_mini_conversation_app.attention.doa_shadow import INTERVAL_LOOKBACK_S


WAKE_SEEK_SECONDS = 0.6


class GazePhase(str, Enum):
    """Operator-visible phases of autonomous attention."""

    OFF = "OFF"
    IDLE = "IDLE"
    ORIENTING = "ORIENTING"
    SEARCHING = "SEARCHING"
    TRACKING = "TRACKING"
    FAULT = "FAULT"


@dataclass(frozen=True)
class WakeRequest:
    """A confirmed utterance and its timestamped world-relative bearing."""

    turn_started: float
    confirmed_at: float
    world_yaw: float
    pose_epoch: float
    side: int | None
    speech_started: float
    camera_recovery_deadline: float = 0.0

    @property
    def deadline(self) -> float:
        """Bound recovery by both the wake window and the original audio evidence."""
        return min(
            max(self.confirmed_at + WAKE_SEEK_SECONDS, self.camera_recovery_deadline),
            self.speech_started + INTERVAL_LOOKBACK_S,
        )


@dataclass(frozen=True)
class FaceAcquisition:
    """The short caller-acquisition window after submitting a wake target."""

    turn_started: float
    started_at: float
    caller_bearing: float | None


class WakeBehavior:
    """Track wake and face acquisition independently of camera and motor APIs."""

    def __init__(self) -> None:
        """Initialize without a pending wake or active acquisition."""
        self._lock = threading.Lock()
        self._pending: WakeRequest | None = None
        self._submitted_turn: float | None = None
        self._acquisition: FaceAcquisition | None = None

    @property
    def pending(self) -> WakeRequest | None:
        """Return the latest confirmed request before applying eligibility gates."""
        with self._lock:
            return self._pending

    @property
    def acquisition(self) -> FaceAcquisition | None:
        """Return the most recently begun face acquisition."""
        with self._lock:
            return self._acquisition

    def set_wake(self, wake: WakeRequest | None) -> None:
        """Replace the pending request when new wake evidence arrives."""
        with self._lock:
            self._pending = wake

    def cancel(self) -> None:
        """Drop pending evidence while preserving the one-turn-per-wake latch."""
        with self._lock:
            self._pending = None
            self._acquisition = None

    def eligible(
        self,
        *,
        now: float,
        turn_started: float | None,
        reconnect_at: float,
        permitted: bool,
    ) -> WakeRequest | None:
        """Return a pending wake only within its turn, media epoch and authorization."""
        with self._lock:
            wake = self._pending
            if (
                permitted
                and wake is not None
                and wake.turn_started == turn_started
                and wake.turn_started != self._submitted_turn
                and min(wake.turn_started, wake.speech_started) > reconnect_at
                and wake.confirmed_at <= now <= wake.deadline
            ):
                return wake
        return None

    def begin_acquisition(self, wake: WakeRequest, now: float) -> FaceAcquisition:
        """Consume one wake when the worker accepts its target."""
        bearing = wake.world_yaw if wake.side is None else None
        acquisition = FaceAcquisition(wake.turn_started, now, bearing)
        with self._lock:
            self._submitted_turn = wake.turn_started
            self._acquisition = acquisition
        return acquisition

    def acquisition_for(self, turn_started: float | None, reconnect_at: float, now: float) -> FaceAcquisition | None:
        """Keep an acquisition on the same speech turn and media session."""
        with self._lock:
            acquisition = self._acquisition
            if acquisition is not None and acquisition.started_at > now:
                return None
            if acquisition is not None and (
                acquisition.turn_started != turn_started or acquisition.started_at <= reconnect_at
            ):
                self._acquisition = None
            return self._acquisition

    def phase(
        self,
        *,
        enabled: bool,
        fault: bool,
        orienting: bool,
        tracking: bool,
        now: float,
        acquisition_seconds: float,
    ) -> GazePhase:
        """Report the effective phase from the behavior and the current movement owner."""
        if not enabled:
            return GazePhase.OFF
        if fault:
            return GazePhase.FAULT
        if orienting:
            return GazePhase.ORIENTING
        if tracking:
            return GazePhase.TRACKING
        acquisition = self.acquisition
        if acquisition is not None and 0 <= now - acquisition.started_at <= acquisition_seconds:
            return GazePhase.SEARCHING
        return GazePhase.IDLE
