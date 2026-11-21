"""Gated voice→motor policy (hardware-free planning; no MovementManager import).

Physical turns remain behind ``REACHY_MINI_VOICE_ORIENT_MOTORS`` (default off).
This module only decides *whether* a wake may move the head and *how far*
(proposed vs clamped step), so tests can assert safety without motors.
"""

from __future__ import annotations

import math
import os
from typing import Any


def voice_orient_max_step_rad() -> float:
    """First-test / safe default: ~15° of new voice-driven yaw per wake."""
    raw = os.environ.get("REACHY_MINI_VOICE_ORIENT_MAX_STEP_DEG", "15").strip()
    try:
        deg = float(raw)
    except ValueError:
        deg = 15.0
    deg = max(1.0, min(45.0, deg))
    return math.radians(deg)


def voice_orient_hold_s() -> float:
    raw = os.environ.get("REACHY_MINI_VOICE_ORIENT_HOLD_S", "2.0").strip()
    try:
        hold = float(raw)
    except ValueError:
        hold = 2.0
    return max(0.5, min(4.0, hold))


def wrap_pi(angle: float) -> float:
    """Wrap to (-π, π]."""
    a = (float(angle) + math.pi) % (2.0 * math.pi) - math.pi
    if a <= -math.pi:
        a += 2.0 * math.pi
    return a


def evaluate_motor_evidence(event: Any) -> dict[str, Any]:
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
    if isinstance(samples, int) and samples < 2 and not (
        corr == "live_doa_at_transcript_arrival" and speech_flag
    ):
        out["decision"] = "reject_too_few_samples"
        return out
    # Temporally consistent: speech-flagged angles in the window should agree.
    if isinstance(span, (int, float)) and math.isfinite(float(span)) and float(span) > 0.7:
        out["decision"] = "reject_inconsistent_doa_span"
        out["detail"] = f"angle_span_rad={float(span):.3f} > 0.7"
        return out

    out["accepted"] = True
    out["decision"] = "accept_speech_correlated"
    return out


def plan_clamped_voice_yaw(
    *,
    current_yaw_rad: float,
    proposed_world_yaw_rad: float,
    max_step_rad: float | None = None,
    yaw_limit_rad: float = 0.85,
) -> dict[str, Any]:
    """Map proposed world yaw → a single bounded step from the current head yaw.

    Never exceeds ``yaw_limit_rad`` or ``max_step_rad`` (default ~15°).
    """
    step_cap = float(voice_orient_max_step_rad() if max_step_rad is None else max_step_rad)
    step_cap = max(0.0, min(math.pi, step_cap))
    lim = max(0.05, float(yaw_limit_rad))
    cur = float(current_yaw_rad)
    prop = float(proposed_world_yaw_rad)
    if not all(math.isfinite(v) for v in (cur, prop, step_cap, lim)):
        return {
            "ok": False,
            "current_yaw_rad": cur,
            "proposed_yaw_rad": prop,
            "commanded_yaw_rad": None,
            "step_rad": None,
            "clamped_to_limit": False,
            "clamped_to_step": False,
            "decision": "reject_nonfinite",
        }
    delta = wrap_pi(prop - cur)
    step = max(-step_cap, min(step_cap, delta))
    clamped_step = abs(step) + 1e-12 < abs(delta)
    commanded = cur + step
    before_limit = commanded
    commanded = max(-lim, min(lim, commanded))
    clamped_limit = abs(commanded - before_limit) > 1e-9
    return {
        "ok": True,
        "current_yaw_rad": cur,
        "proposed_yaw_rad": prop,
        "proposed_yaw_deg": math.degrees(prop),
        "commanded_yaw_rad": commanded,
        "commanded_yaw_deg": math.degrees(commanded),
        "step_rad": step,
        "step_deg": math.degrees(step),
        "delta_before_step_rad": delta,
        "max_step_rad": step_cap,
        "yaw_limit_rad": lim,
        "clamped_to_limit": clamped_limit,
        "clamped_to_step": clamped_step,
        "decision": "command_step",
    }
