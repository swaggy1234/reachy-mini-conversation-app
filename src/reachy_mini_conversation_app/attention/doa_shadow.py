"""Conservative acoustic face proposals that never authorize motion or identity."""

from __future__ import annotations
import math
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.attention.doa_history import DoAHistoryBuffer
from reachy_mini_conversation_app.attention.doa_geometry import world_yaw_from_doa


def assess_interval(
    history: DoAHistoryBuffer,
    *,
    start: float | None,
    end: float | None,
    now: float,
    head_at_start: NDArray[np.float64] | None,
    head_at_end: NDArray[np.float64] | None,
    bearings: Mapping[int, float],
    self_speech: bool = False,
    overlapping: bool = False,
) -> dict[str, object]:
    """Assess a finalized VAD/STT turn using strictly in-window raw observations."""
    result: dict[str, object] = {
        "reason": "missing_or_stale_vad_interval",
        "candidate_track_id": None,
        "motor_eligible": False,
        "interval": [start, end],
    }
    if self_speech or overlapping:
        result["reason"] = "assistant_playback" if self_speech else "overlapping_speech"
        return result
    if start is None or end is None or not now - 3.5 <= start < end <= now:
        return result
    samples = {
        s.mono_ts: s
        for s in history.samples_in_window(start, end)
        if s.status == "LIVE" and s.angle_rad is not None and 0 <= s.angle_rad <= math.pi
    }
    flagged = [s for s in samples.values() if s.speech_detected]
    pool = flagged or list(samples.values())
    angles = sorted(float(s.angle_rad) for s in pool if s.angle_rad is not None)
    span = angles[-1] - angles[0] if angles else None
    result.update(sample_count=len(samples), speech_flag_count=len(flagged), angle_span_rad=span)
    if len(angles) < (2 if flagged else 3):
        result["reason"] = "too_few_in_window_polls"
        return result
    if span is not None and span > math.radians(15):
        result["reason"] = "unstable_direction"
        return result
    angle = angles[len(angles) // 2]
    result.update(angle_rad=angle, head_relative_yaw_rad=math.pi / 2 - angle)
    if head_at_start is None or head_at_end is None:
        result["reason"] = "missing_interval_head_pose"
        return result
    delta = head_at_start[:3, :3].T @ head_at_end[:3, :3]
    if not np.all(np.isfinite(delta)) or np.trace(delta) < 1 + 2 * math.cos(math.radians(3)):
        result["reason"] = "head_pose_changed"
        return result
    yaw = world_yaw_from_doa(angle, head_at_end)
    result["world_yaw_rad"] = yaw
    ranked = sorted(
        (abs(math.remainder(bearing - yaw, math.tau)), track_id)
        for track_id, bearing in bearings.items()
        if math.isfinite(bearing)
    )
    if not ranked or ranked[0][0] > math.radians(20):
        result["reason"] = "no_matching_face"
    elif len(ranked) > 1 and ranked[1][0] - ranked[0][0] < math.radians(12):
        result["reason"] = "ambiguous_faces"
    else:
        result["reason"] = "speech_flag_supported_shadow" if flagged else "vad_stt_supported_shadow_no_firmware_flag"
        result["candidate_track_id"] = ranked[0][1]
        result["angular_error_rad"] = ranked[0][0]
        result["attention_proposal"] = "consider_face"
    return result
