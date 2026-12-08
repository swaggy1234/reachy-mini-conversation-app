"""Read-only measured pose and closed-turn attribution diagnostics."""

from __future__ import annotations
import sys
import json
import math
import time
from pathlib import Path
from urllib.request import urlopen

import numpy as np


sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "reachy_mini_conversation_app" / "src"))
from reachy_mini_conversation_app.attention.doa_geometry import world_yaw_from_doa  # noqa: E402


def read_pose(host: str) -> dict:
    """Read the measured head pose matrix and body yaw from the daemon, or an error."""
    try:
        with urlopen(
            f"http://{host}:8000/api/state/full?with_doa=false&use_pose_matrix=true", timeout=0.35
        ) as response:
            payload = json.load(response)
        pose = np.asarray(payload["head_pose"]["m"], dtype=float).reshape(4, 4)
        body = float(payload["body_yaw"])
        if not np.isfinite(pose).all() or not math.isfinite(body):
            raise ValueError("nonfinite pose")
        return {"matrix": pose, "body": body, "received_mono": time.monotonic()}
    except (KeyError, TypeError, OSError, ValueError) as exc:
        return {"error": str(exc), "received_mono": time.monotonic()}


def pose_diagnostics(pose: dict, angle: float | None, doa_received: float | None) -> dict:
    """Report head, body and DoA voice bearings when pose and DoA receipts are close in time."""
    result = {"pose_received_mono": pose.get("received_mono"), "room_heading_deg": None, "error": pose.get("error")}
    matrix = pose.get("matrix")
    if matrix is None:
        return result
    head = math.atan2(matrix[1, 0], matrix[0, 0])
    body = pose["body"]
    result.update(
        head_reference_deg=math.degrees(head),
        body_reference_deg=math.degrees(body),
        head_relative_to_body_deg=math.degrees(math.remainder(head - body, math.tau)),
    )
    skew = abs(pose["received_mono"] - doa_received) if doa_received is not None else None
    result["doa_pose_receipt_skew_ms"] = skew * 1000 if skew is not None else None
    if angle is not None and 0 <= angle <= math.pi and skew is not None and skew <= 0.18:
        direction = world_yaw_from_doa(angle, matrix)
        result.update(
            voice_reference_deg=math.degrees(direction),
            voice_relative_to_body_deg=math.degrees(math.remainder(direction - body, math.tau)),
        )
    return result


def shadow_attribution(overlay: dict, tracks: list, calibration, now: float, *, same_clock: bool = True) -> dict:
    """Cross-check the existing closed-turn proposal against calibrated face geometry."""
    asd = overlay.get("asd") or {}
    mp = overlay.get("multiparty") or {}
    interval = (asd.get("doa") or {}).get("interval_shadow") or {}
    decision = {
        "status": "UNKNOWN",
        "candidate_track_id": None,
        "motor_eligible": False,
        "vad_speech": asd.get("vad_speech"),
        "social_primary": (mp.get("social") or {}).get("primary"),
        "interval": interval.get("interval"),
        "face_timestamp_mono": mp.get("face_timestamp_mono"),
        "speech_flag_count": interval.get("speech_flag_count"),
        "sample_count": interval.get("sample_count"),
        "interval_evidence": interval.get("reason"),
    }
    if not same_clock:
        return {**decision, "reason": "unverified_camera_clock"}
    if not calibration.validated:
        return {**decision, "reason": "calibration_unvalidated"}
    if asd.get("assistant_speaking") or mp.get("evidence_scene") in {
        "overlap",
        "overlapping_speech",
        "multiple_speakers",
    }:
        return {**decision, "reason": "playback_or_overlap"}
    candidate = interval.get("candidate_track_id")
    flags = interval.get("speech_flag_count")
    if (
        interval.get("reason") != "speech_flag_supported_shadow"
        or type(candidate) is not int
        or type(flags) is not int
        or flags < 2
    ):
        return {**decision, "reason": interval.get("reason") or "no_closed_supported_speech_interval"}
    bounds = interval.get("interval")
    end = bounds[-1] if isinstance(bounds, list) and len(bounds) == 2 else None
    frame = decision["face_timestamp_mono"]
    if (
        type(end) not in (int, float)
        or type(frame) not in (int, float)
        or not 0 <= now - end <= 1.5
        or not 0 <= now - frame <= 0.65
        or abs(frame - end) > 0.45
    ):
        return {**decision, "reason": "stale_or_unsynchronized_interval_and_face"}
    angle = interval.get("angle_rad")
    if type(angle) not in (int, float) or not math.isfinite(angle):
        return {**decision, "reason": "missing_interval_angle"}
    calibrated = angle - calibration.offset_rad
    if not 0 <= calibrated <= math.pi:
        return {**decision, "reason": "interval_outside_calibrated_semicircle"}
    ranked = sorted(
        (abs(t.face_bearing_rad - calibrated), t.track_id) for t in tracks if t.face_bearing_rad is not None
    )
    if not ranked or ranked[0][1] != candidate or ranked[0][0] > math.radians(20):
        return {**decision, "reason": "calibrated_geometry_disagrees"}
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < math.radians(12):
        return {**decision, "reason": "ambiguous_calibrated_match"}
    return {
        **decision,
        "status": "SUPPORTED_SHADOW",
        "candidate_track_id": candidate,
        "reason": "closed_vad_interval_firmware_and_calibrated_face_agree",
        "angular_error_deg": math.degrees(ranked[0][0]),
        "confidence": "spatially supported; no identity or motor authority",
    }
