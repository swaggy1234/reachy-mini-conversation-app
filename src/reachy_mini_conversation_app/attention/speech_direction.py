"""Experimental time-aligned direction proposals, separate from speaker identity."""

from __future__ import annotations
import os
import math
from dataclasses import dataclass
from collections.abc import Mapping, Sequence

import numpy as np
from numpy.typing import NDArray

from .doa_history import DoASample
from .doa_geometry import world_yaw_from_doa
from reachy_mini_conversation_app.robot_feedback import HeadPoseFeedback, MeasuredHeadPose


def speech_direction_enabled() -> bool:
    """Enable the experimental speech-direction adapter."""
    return os.getenv("REACHY_MINI_SPEECH_DIRECTION") == "1"


def speech_direction_motors_enabled() -> bool:
    """Permit the adapter input to reach an independently armed group motor path."""
    return os.getenv("REACHY_MINI_SPEECH_DIRECTION_MOTORS") == "1"


def _distance(first: float, second: float) -> float:
    return abs(math.remainder(first - second, math.tau))


@dataclass(frozen=True)
class DirectionProposal:
    """An acoustic gaze suggestion with no identity or standalone motor authority."""

    reason: str
    track_id: int | None = None
    world_yaw_rad: float | None = None
    evidence: str = "none"
    confidence: float = 0.0
    orientation_yaw_rad: float | None = None
    nearest_face_error_rad: float | None = None


_MAX_FACE_ERROR_RAD = math.radians(20)
_MIN_FACE_MARGIN_RAD = math.radians(12)


def acquire_voice_face(yaw: float, faces: Mapping[int, float]) -> int | None:
    """Acquire a uniquely consistent face after an audio-only proposal."""
    if not math.isfinite(yaw):
        return None
    ranked = _rank_face_bearings(yaw, faces)
    if not ranked or ranked[0][0] > _MAX_FACE_ERROR_RAD or _ambiguous_faces(ranked):
        return None
    return ranked[0][1]


def _rank_face_bearings(yaw: float, faces: Mapping[int, float]) -> list[tuple[float, int]]:
    return sorted((_distance(bearing, yaw), track) for track, bearing in faces.items() if math.isfinite(bearing))


def _ambiguous_faces(ranked: list[tuple[float, int]]) -> bool:
    return len(ranked) > 1 and ranked[1][0] - ranked[0][0] < _MIN_FACE_MARGIN_RAD


class SpeechDirectionAdapter:
    """Robust robot-reference bearing estimates using measured capture poses."""

    def __init__(
        self, *, reflect: bool = False, hold_s: float = 0.65, feedback: HeadPoseFeedback | None = None
    ) -> None:
        """Keep a short pose history on the same monotonic clock as DoA receipt."""
        self.reflect = reflect
        self.calibration_offset_rad = 0.0
        self.hold_s = hold_s
        self._feedback = HeadPoseFeedback() if feedback is None else feedback
        self._last_direction: float | None = None
        self._last_stamp = float("-inf")
        self._accept_after = float("-inf")

    def reset_observations(self, cutoff: float) -> None:
        """Drop pre-reconnect pose and acoustic evidence."""
        self._last_direction = None
        self._last_stamp = float("-inf")
        self._accept_after = cutoff

    def observe_pose(self, timestamp: float, pose: NDArray[np.float64] | None, *, feedback_epoch: float = 0.0) -> None:
        """Record a timestamped head matrix in the robot kinematic reference."""
        self._feedback.observe(timestamp, pose, epoch=feedback_epoch)

    def pose_sample_near(self, timestamp: float, *, after: float | None = None) -> MeasuredHeadPose | None:
        """Find a nearby measured sample without borrowing from a later feedback epoch."""
        cutoff = self._accept_after if after is None else after
        return self._feedback.near(timestamp, after=cutoff)

    def pose_near(self, timestamp: float, *, after: float | None = None) -> NDArray[np.float64] | None:
        """Return the measured matrix within the observation skew limit."""
        sample = self.pose_sample_near(timestamp, after=after)
        return sample.matrix if sample is not None else None

    def propose(
        self,
        samples: Sequence[DoASample],
        faces: Mapping[int, float],
        *,
        now: float,
        vad: bool | None,
        speech_started: float | None = None,
        assistant_speaking: bool = False,
        overlapping: bool = False,
    ) -> DirectionProposal:
        """Use VAD when available; otherwise require repeated firmware corroboration."""
        if assistant_speaking or overlapping:
            self._last_direction = None
            self._accept_after = now
            return DirectionProposal("assistant_playback" if assistant_speaking else "overlap")
        yaws: list[tuple[float, float]] = []
        speech_flags: set[float] = set()
        orientation_yaw = None
        if vad is not False:
            first = max(now - 0.9, self._accept_after)
            if vad and speech_started is not None:
                first = max(first, speech_started)
            for sample in {row.mono_ts: row for row in samples}.values():
                raw = sample.angle_rad
                if (
                    not first < sample.mono_ts <= now
                    or sample.status != "LIVE"
                    or raw is None
                    or not 0 <= raw <= math.pi
                    or (vad is None and not sample.speech_detected)
                ):
                    continue
                pose = self.pose_near(sample.mono_ts)
                if pose is not None:
                    yaw = world_yaw_from_doa(
                        raw, pose, reflect=self.reflect, yaw_offset_rad=self.calibration_offset_rad
                    )
                    yaws.append((sample.mono_ts, yaw))
                    if sample.speech_detected:
                        speech_flags.add(sample.mono_ts)
        evidence = "vad_direction" if vad else "firmware_direction"
        if len(yaws) >= (3 if vad else 2):
            center = min((yaw for _, yaw in yaws), key=lambda yaw: sum(_distance(yaw, other) for _, other in yaws))
            cluster = [(stamp, yaw) for stamp, yaw in yaws if _distance(yaw, center) <= math.radians(15)]
            if (
                len(cluster) * 3 >= len(yaws) * 2
                and max(stamp for stamp, _ in cluster) - min(stamp for stamp, _ in cluster) >= 0.16
            ):
                direction = math.atan2(
                    sum(math.sin(yaw) for _, yaw in cluster), sum(math.cos(yaw) for _, yaw in cluster)
                )
                if self._last_direction is None or _distance(direction, self._last_direction) >= math.radians(6):
                    self._last_direction = direction
                self._last_stamp = max(stamp for stamp, _ in cluster)
                if (
                    vad is True
                    and speech_started is not None
                    and not faces
                    and now - self._last_stamp <= 0.35
                    and any(stamp in speech_flags and now - stamp <= 0.45 for stamp, _ in cluster)
                ):
                    orientation_yaw = direction
            else:
                return DirectionProposal("conflicting_directions")
        if self._last_direction is None or now - self._last_stamp >= self.hold_s:
            return DirectionProposal("no_recent_direction")
        direction = self._last_direction
        if not yaws or now - self._last_stamp > 0.35:
            return DirectionProposal(
                "holding_previous_direction",
                world_yaw_rad=direction,
                evidence="hold",
                confidence=max(0.0, 1 - (now - self._last_stamp) / self.hold_s),
            )
        ranked = _rank_face_bearings(direction, faces)
        if not ranked or ranked[0][0] > _MAX_FACE_ERROR_RAD:
            return DirectionProposal(
                "offscreen_or_unmatched",
                world_yaw_rad=direction,
                evidence=evidence,
                orientation_yaw_rad=orientation_yaw,
                nearest_face_error_rad=ranked[0][0] if ranked else None,
            )
        if _ambiguous_faces(ranked):
            return DirectionProposal(
                "ambiguous_faces", world_yaw_rad=direction, evidence=evidence, nearest_face_error_rad=ranked[0][0]
            )
        return DirectionProposal(
            "provisional_face",
            ranked[0][1],
            direction,
            evidence,
            (0.75 if vad else 0.55) * max(0.0, 1 - (now - self._last_stamp) / self.hold_s),
            nearest_face_error_rad=ranked[0][0],
        )
