"""Verified Reachy Mini DoA angle conventions (SDK 1.11.0 + XVF3800).

Source of truth (installed package, not guessed host-side math):

* ``reachy_mini.media.audio_doa.AudioDoA`` — reads ReSpeaker USB
  ``DOA_VALUE_RADIANS``; documents ``0=left, π/2=front, π=right``.
* ``reachy_mini.daemon.app.routers.state.get_doa`` — same convention on
  ``GET /api/state/doa``.
* On-chip localization is XMOS XVF3800 adaptive beamforming / beam selection
  (see XMOS user guide). The Python SDK does **not** run GCC-PHAT or TDOA;
  it only reads firmware registers over USB.

Coordinate frame: microphone-array / robot-head-relative azimuth in
``[0, π]`` for the linear array layout used by Reachy Mini Audio.
Head yaw changes the world direction of that relative bearing; convert with
the head rotation matrix as in ``SoundDirectionReader``.
"""

from __future__ import annotations
import math
from typing import Any

import numpy as np
from numpy.typing import NDArray


# SDK / daemon documented endpoints of the semicircle.
DOA_LEFT_RAD = 0.0
DOA_FRONT_RAD = math.pi / 2
DOA_RIGHT_RAD = math.pi

# Match tools/test_doa_spatial.py bins used in live spatial tests.
_BIN_MARGIN_RAD = 0.35


def doa_degrees(angle_rad: float | None) -> float | None:
    """Convert DoA radians to degrees, or None when missing/non-finite."""
    if angle_rad is None:
        return None
    try:
        value = float(angle_rad)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(value):
        return None
    return math.degrees(value)


def doa_bin(angle_rad: float | None) -> str:
    """Coarse LEFT / CENTER / RIGHT for the SDK semicircle convention."""
    if angle_rad is None or not math.isfinite(float(angle_rad)):
        return "?"
    a = abs(float(angle_rad))
    if a < DOA_FRONT_RAD - _BIN_MARGIN_RAD:
        return "LEFT"
    if a > DOA_FRONT_RAD + _BIN_MARGIN_RAD:
        return "RIGHT"
    return "CENTER"


def head_relative_unit_vector(angle_rad: float) -> NDArray[np.float64]:
    """Return the unit direction in the head/array frame used by SoundDirectionReader.

    Reachy axes: x forward, y left, z up. SDK angle ``a`` maps to
    ``[sin(a), cos(a), 0]`` so that:
    - ``a=0`` (left) → +Y
    - ``a=π/2`` (front) → +X
    - ``a=π`` (right) → −Y
    """
    a = float(angle_rad)
    return np.array([math.sin(a), math.cos(a), 0.0], dtype=np.float64)


def world_yaw_from_doa(
    angle_rad: float,
    head_pose_4x4: NDArray[np.float64],
    *,
    reflect: bool = False,
    yaw_offset_rad: float = 0.0,
) -> float:
    """Map the microphone convention into the measured head frame and rotate to world yaw."""
    angle = math.pi - angle_rad if reflect else angle_rad
    direction = head_pose_4x4[:3, :3] @ head_relative_unit_vector(angle)
    return math.remainder(math.atan2(float(direction[1]), float(direction[0])) + yaw_offset_rad, math.tau)


def proposed_gaze_payload(
    *,
    angle_rad: float | None,
    speech_detected: bool,
    status: str,
    head_pose_4x4: NDArray[np.float64] | None = None,
) -> dict[str, Any]:
    """Safe dry-run gaze proposal — never commands motors."""
    deg = doa_degrees(angle_rad)
    bin_name = doa_bin(angle_rad)
    payload: dict[str, Any] = {
        "convention": "0=left, pi/2=front, pi=right (SDK audio_doa /api/state/doa)",
        "coordinate_frame": "robot_head_relative_mic_array",
        "algorithm_source": (
            "XMOS XVF3800 on-chip adaptive beamforming / beam selection; "
            "SDK reads DOA_VALUE_RADIANS over USB (no host-side TDOA)"
        ),
        "angle_rad": angle_rad if status == "LIVE" else None,
        "angle_deg": deg if status == "LIVE" else None,
        "direction_bin": bin_name if status == "LIVE" else "?",
        "speech_detected": bool(speech_detected) if status == "LIVE" else False,
        "proposed_world_yaw_rad": None,
        "proposed_world_yaw_deg": None,
        "ready_for_motor": False,
        "reason": "quiet_or_unavailable",
    }
    if status != "LIVE" or not speech_detected or angle_rad is None:
        if status == "STALE":
            payload["reason"] = "stale_doa_not_current_speech"
        elif status == "UNAVAILABLE":
            payload["reason"] = "doa_unavailable"
        else:
            payload["reason"] = "no_live_speech"
        return payload
    if head_pose_4x4 is None:
        payload["reason"] = "live_speech_missing_head_pose"
        # Still expose head-relative proposal for the compass.
        payload["proposed_head_relative_rad"] = float(angle_rad)
        payload["proposed_head_relative_deg"] = deg
        return payload
    yaw = world_yaw_from_doa(float(angle_rad), head_pose_4x4)
    payload["proposed_world_yaw_rad"] = yaw
    payload["proposed_world_yaw_deg"] = math.degrees(yaw)
    payload["proposed_head_relative_rad"] = float(angle_rad)
    payload["proposed_head_relative_deg"] = deg
    payload["reason"] = "live_speech_doa"
    payload["ready_for_motor"] = False  # motors require explicit future flag
    return payload
