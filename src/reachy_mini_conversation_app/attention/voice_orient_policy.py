"""Gated voice→motor policy (hardware-free planning; no MovementManager import).

Physical turns remain behind ``REACHY_MINI_VOICE_ORIENT_MOTORS`` (default off).
This module only decides *whether* a wake may move the head and *how far*
(proposed vs clamped step), so tests can assert safety without motors.
"""

from __future__ import annotations
import os
import math
from typing import Any


HEAD_BODY_YAW_LIMIT_RAD = math.radians(65)


def voice_orient_max_step_rad() -> float | None:
    """Return the optional supervised-trial step cap."""
    raw = os.environ.get("REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG", "").strip()
    if not raw:
        return None
    try:
        deg = float(raw)
    except ValueError:
        deg = 5.0
    return math.radians(max(1.0, min(45.0, deg)) if math.isfinite(deg) else 5.0)


def voice_orient_hold_s() -> float:
    """Return the voice-orient hold time from env, clamped to 0.5-4 s (default 4 s, or 2 s with a step cap)."""
    default = 4.0 if voice_orient_max_step_rad() is None else 2.0
    try:
        hold = float(os.environ.get("REACHY_MINI_VOICE_ORIENT_HOLD_S", str(default)))
    except ValueError:
        hold = default
    return max(0.5, min(4.0, hold)) if math.isfinite(hold) else default


def wrap_pi(angle: float) -> float:
    """Wrap to (-π, π]."""
    a = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    if a <= -math.pi:
        a += 2.0 * math.pi
    return a


def voice_no_hesitation() -> bool:
    """Operator decision (2026-12-07, "for right now"): turn to the best-guess bearing without evidence checks.

    Only the acoustic evidence gates are skipped. Motor feedback, joint limits, the stall stop, faults and
    STOP MOTION stay in force in MovementManager.
    """
    return os.getenv("REACHY_MINI_VOICE_NO_HESITATION", "0") == "1"


def evaluate_motor_evidence(event: Any, *, supported_side: bool = False) -> dict[str, Any]:
    """Accept only speech-correlated, non-weak DoA for physical orientation.

    Preferred: firmware ``speech_detected`` samples in the utterance window
    (``doa_matched_speech_interval`` / ``doa_fresh_for_speech``).
    Rejects ``weak_interval_doa`` / angles without a speech flag.
    """
    kind = getattr(event, "target_kind", None)
    reason = str(getattr(event, "reason", "") or "")
    corr = str(getattr(event, "correlation_reason", "") or "")
    fresh = bool(getattr(event, "doa_fresh_for_speech", False))
    speech_flag = bool(getattr(event, "speech_detected_doa", False))
    angle = getattr(event, "doa_angle_rad", None)
    samples = getattr(event, "doa_sample_count", None)
    speech_samples = getattr(event, "speech_sample_count", None)
    span = getattr(event, "doa_angle_span_rad", None)

    out: dict[str, Any] = {
        "accepted": False,
        "raw_doa_rad": float(angle) if isinstance(angle, (int, float)) else None,
        "correlation_reason": corr,
        "reason_gate": reason,
        "fresh": fresh,
        "speech_detected": speech_flag,
        "decision": "reject",
    }

    if kind != "offscreen_voice":
        out["decision"] = "reject_not_offscreen"
        out["detail"] = "motors only for offscreen_voice; visible faces use face-follow"
        return out
    if angle is None or not math.isfinite(float(angle)):
        out["decision"] = "reject_missing_doa"
        return out
    if voice_no_hesitation():
        out["accepted"] = True
        out["decision"] = "accept_best_guess_no_hesitation"
        return out
    if "weak" in reason.lower() or "without_speech_flag" in corr:
        out["decision"] = "reject_weak_interval_doa"
        out["detail"] = "require speech-correlated DoA, not weak_interval fallback"
        return out
    if not fresh and corr != "doa_matched_speech_interval":
        out["decision"] = "reject_not_speech_correlated"
        return out
    if not speech_flag and corr != "doa_matched_speech_interval":
        out["decision"] = "reject_no_speech_flag"
        return out
    if isinstance(speech_samples, int) and speech_samples < 1:
        out["decision"] = "reject_no_speech_samples"
        return out
    if isinstance(samples, int) and samples < 2 and not (corr == "live_doa_at_transcript_arrival" and speech_flag):
        out["decision"] = "reject_too_few_samples"
        return out
    # Temporally consistent: speech-flagged angles in the window should agree.
    if not supported_side and isinstance(span, (int, float)) and math.isfinite(float(span)) and float(span) > 0.7:
        out["decision"] = "reject_inconsistent_doa_span"
        out["detail"] = f"angle_span_rad={float(span):.3f} > 0.7"
        return out

    out["accepted"] = True
    out["decision"] = "accept_speech_side" if supported_side else "accept_speech_correlated"
    return out


def plan_clamped_voice_yaw(
    *,
    current_yaw_rad: float,
    proposed_world_yaw_rad: float,
    max_step_rad: float | None = None,
    yaw_limit_rad: float = 0.85,
    body_yaw_rad: float | None = None,
    wake_side: int | None = None,
    side_step_limit_rad: float | None = None,
) -> dict[str, Any]:
    """Clamp the corrected bearing to head-only travel and an optional trial step."""
    step_cap = voice_orient_max_step_rad() if max_step_rad is None else float(max_step_rad)
    lim = float(yaw_limit_rad)
    cur, prop = float(current_yaw_rad), float(proposed_world_yaw_rad)
    if (
        not all(math.isfinite(v) for v in (cur, prop, lim))
        or lim <= 0.0
        or (step_cap is not None and (not math.isfinite(step_cap) or step_cap < 0.0))
        or (body_yaw_rad is not None and not math.isfinite(body_yaw_rad))
        or wake_side not in {None, -1, 1}
    ):
        return {
            "ok": False,
            "commanded_yaw_rad": None,
            "decision": "reject_nonfinite_or_invalid_limit",
        }

    bearing = wrap_pi(prop)
    lower, upper = -lim, lim
    if body_yaw_rad is not None:
        lower = max(lower, body_yaw_rad - HEAD_BODY_YAW_LIMIT_RAD)
        upper = min(upper, body_yaw_rad + HEAD_BODY_YAW_LIMIT_RAD)
    if lower > upper:
        return {"ok": False, "commanded_yaw_rad": None, "decision": "reject_head_body_limits"}
    bounded_bearing = min(upper, max(lower, bearing))
    if wake_side is not None:
        side_step_limit = math.radians(10) if side_step_limit_rad is None else float(side_step_limit_rad)
        step_cap = side_step_limit if step_cap is None else min(side_step_limit, step_cap)
    if step_cap is not None:
        lower = max(lower, cur - step_cap)
        upper = min(upper, cur + step_cap)
        if lower > upper:
            return {"ok": False, "commanded_yaw_rad": None, "decision": "reject_trial_step_outside_limits"}
    commanded = min(upper, max(lower, bounded_bearing))
    step = commanded - cur
    if wake_side is not None and step * wake_side <= 0:
        return {"ok": False, "commanded_yaw_rad": None, "decision": "reject_no_room_for_side_step"}
    return {
        "ok": True,
        "current_yaw_rad": cur,
        "proposed_world_yaw_rad": prop,
        "proposed_yaw_deg": math.degrees(prop),
        "commanded_yaw_rad": commanded,
        "commanded_yaw_deg": math.degrees(commanded),
        "step_rad": step,
        "step_deg": math.degrees(step),
        "delta_before_step_rad": bounded_bearing - cur,
        "max_step_rad": step_cap,
        "yaw_limit_rad": lim,
        "clamped_to_limit": abs(bounded_bearing - bearing) > 1e-9,
        "clamped_to_step": abs(commanded - bounded_bearing) > 1e-9,
        "decision": "command_step",
    }
