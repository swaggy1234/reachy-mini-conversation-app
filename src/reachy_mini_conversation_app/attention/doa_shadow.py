"""Conservative acoustic face proposals that never authorize motion or identity."""

from __future__ import annotations
import os
import math
from typing import cast
from collections.abc import Mapping

import numpy as np
from numpy.typing import NDArray

from reachy_mini_conversation_app.attention.doa_history import DoAHistoryBuffer, majority_cluster
from reachy_mini_conversation_app.attention.doa_geometry import world_yaw_from_doa


# Speech start may be this old when assessed: STT over the robot's Wi-Fi delivers transcripts late (2026-12-06).
INTERVAL_LOOKBACK_S = 6.0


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
    reflect: bool = False,
    yaw_offset_rad: float = 0.0,
    pose_continuous: bool = True,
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
    if start is None or end is None or not now - INTERVAL_LOOKBACK_S <= start < end <= now:
        return result
    samples = {
        s.mono_ts: s
        for s in history.samples_in_window(start, end)
        if s.status == "LIVE" and s.angle_rad is not None and 0 <= s.angle_rad <= math.pi
    }
    flagged = [s for s in samples.values() if s.speech_detected]
    held = [
        s
        for s in history.samples_in_window(start - INTERVAL_LOOKBACK_S, start)
        if s.mono_ts < start and s.status == "LIVE" and s.angle_rad is not None
    ]
    if flagged and held:
        # The array holds its last angle between sounds. Leading unflagged polls that still report the
        # angle held from before this utterance are the previous sound, not the caller
        # (live 12:33:55: held 75° for ~59 s, then 75, 130*, 130, 130 ...).
        held_angle = float(cast(float, max(held, key=lambda s: s.mono_ts).angle_rad))
        first_flag = min(s.mono_ts for s in flagged)
        for stamp in sorted(samples):
            sample = samples[stamp]
            if stamp >= first_flag or abs(float(cast(float, sample.angle_rad)) - held_angle) > math.radians(1):
                break
            del samples[stamp]
    flagged = majority_cluster(flagged)
    pool = flagged or list(samples.values())
    if len(flagged) == 1:
        # One hardware flag seeds a cluster from distinct polls inside the same VAD turn.
        seed = flagged[0].mono_ts
        nearby = [s for s in samples.values() if abs(s.mono_ts - seed) <= 0.65]
        if len(nearby) >= 3 and max(s.mono_ts for s in nearby) - min(s.mono_ts for s in nearby) >= 0.30:
            pool = nearby
    angles = sorted(float(s.angle_rad) for s in pool if s.angle_rad is not None)
    span = angles[-1] - angles[0] if angles else None
    result.update(
        sample_count=len(samples),
        speech_flag_count=len(flagged),
        direction_sample_count=len(pool),
        angle_span_rad=span,
    )
    # Diagnostic only: raw in-window polls (degrees, firmware speech flag, in direction pool) in time order.
    pooled = {s.mono_ts for s in pool}
    result["polls"] = [
        (round(math.degrees(float(s.angle_rad)), 1), bool(s.speech_detected), stamp in pooled)
        for stamp, s in sorted(samples.items())
        if s.angle_rad is not None
    ]
    result["poll_times_ms"] = [round((stamp - start) * 1000) for stamp in sorted(samples)]
    result["interval_ms"] = round((end - start) * 1000)
    # Operator decision (2026-12-07): no hesitation, take the best guess from whatever was heard.
    best_guess = os.getenv("REACHY_MINI_VOICE_NO_HESITATION", "0") == "1"
    if len(angles) < (1 if best_guess else 2 if flagged else 3):
        result["reason"] = "too_few_in_window_polls"
        return result
    wide_direction = span is not None and span > math.radians(15) and not best_guess
    if wide_direction and (len(samples) < 3 or max(samples) - min(samples) < 0.30):
        result["reason"] = "unstable_direction"
        return result
    angle = angles[len(angles) // 2]
    relative_yaw = math.pi / 2 - angle
    result.update(
        angle_rad=angle,
        head_relative_yaw_rad=-relative_yaw if reflect else relative_yaw,
        convention="reflected" if reflect else "raw",
    )
    if head_at_start is None or head_at_end is None:
        result["reason"] = "missing_interval_head_pose"
        return result
    # Operator decision (2026-12-06): a feedback gap during the utterance is irrelevant when the measured head
    # pose at its start and end still agree within 3° (checked next); the bearing stays head-relative.
    result["pose_feedback_gap"] = not pose_continuous
    delta = head_at_start[:3, :3].T @ head_at_end[:3, :3]
    if not np.all(np.isfinite(delta)) or (np.trace(delta) < 1 + 2 * math.cos(math.radians(3)) and not best_guess):
        result["reason"] = "head_pose_changed"
        return result
    if wide_direction:
        result["reason"] = "unstable_direction"
        head_yaw = math.atan2(float(head_at_end[1, 0]), float(head_at_end[0, 0]))
        offsets = {
            stamp: math.remainder(
                world_yaw_from_doa(sample.angle_rad, head_at_end, reflect=reflect, yaw_offset_rad=yaw_offset_rad)
                - head_yaw,
                math.tau,
            )
            for stamp, sample in samples.items()
            if sample.angle_rad is not None
        }
        margin = math.radians(12)
        if flagged:
            side = 1 if offsets[flagged[0].mono_ts] > 0 else -1
        else:
            side = 1 if sorted(offsets.values())[len(offsets) // 2] > 0 else -1
        support = [stamp for stamp, offset in offsets.items() if side * offset >= margin]
        # Near-center polls can abstain. Speech-flagged polls must support the same side. Without any
        # firmware speech flag, every in-turn poll must clearly support one side.
        if (
            len(support) >= 3
            and max(support) - min(support) >= 0.30
            and all(side * offset >= 0 for offset in offsets.values())
            and all(sample.mono_ts in support for sample in flagged)
            and (bool(flagged) or len(support) == len(offsets))
        ):
            nearest = min((offsets[stamp] for stamp in support), key=abs)
            result.update(
                reason="speech_side_supported",
                side_orientation_yaw_rad=math.remainder(head_yaw + nearest, math.tau),
                wake_side=side,
            )
        return result
    yaw = world_yaw_from_doa(angle, head_at_end, reflect=reflect, yaw_offset_rad=yaw_offset_rad)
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
