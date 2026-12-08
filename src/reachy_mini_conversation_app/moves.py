"""Movement system driving sequential primary moves.

Design overview
- Primary moves (emotions, dances, goto, breathing) are mutually exclusive and run
  sequentially.
- There is a single control point to the robot: `ReachyMini.set_target`.
- The control loop runs near 60 Hz and is phase-aligned via a monotonic clock.
- Idle behaviour starts an infinite `BreathingMove` after a short inactivity delay
  unless listening is active.

Threading model
- A dedicated worker thread owns all real-time state and issues `set_target`
  commands.
- Other threads communicate via a command queue (enqueue moves, mark activity,
  toggle listening).

Units and frames
- Antennas and `body_yaw` are in radians.

Safety
- Listening freezes antennas, then blends them back on unfreeze.
- Interpolations and blends are used to avoid jumps at all times.
- `set_target` errors are rate-limited in logs.
"""

from __future__ import annotations
import os
import math
import time
import logging
import threading
from queue import Empty, Queue
from typing import Any, Dict, Tuple, cast
from collections import deque
from dataclasses import field, dataclass
from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from reachy_mini.io.protocol import StopMoveCmd
from reachy_mini.motion.move import Move
from reachy_mini.reachy_mini import SLEEP_HEAD_POSE
from reachy_mini.utils.interpolation import distance_between_poses, linear_pose_interpolation
from reachy_mini_conversation_app.head_control import TrackingAxis, TrackingSettings
from reachy_mini_conversation_app.robot_feedback import HEAD_POSE_MAX_SKEW_S, MeasuredHeadPose
from reachy_mini_conversation_app.attention.group_gaze import GlanceLease
from reachy_mini_conversation_app.attention.voice_orient_policy import HEAD_BODY_YAW_LIMIT_RAD


logger = logging.getLogger(__name__)

_SLEEP_HEAD_TRANSLATION_TOLERANCE_M = 0.05
_SLEEP_HEAD_ROTATION_TOLERANCE_RAD = 0.35


def _is_sleep_head_pose(head_pose: NDArray[np.float64]) -> bool:
    pose_distances = distance_between_poses(head_pose, SLEEP_HEAD_POSE)
    translation_distance = float(pose_distances[0])
    rotation_angle = float(pose_distances[1])
    return (
        translation_distance <= _SLEEP_HEAD_TRANSLATION_TOLERANCE_M
        and rotation_angle <= _SLEEP_HEAD_ROTATION_TOLERANCE_RAD
    )


# Configuration constants
CONTROL_LOOP_FREQUENCY_HZ = 60.0  # Hz - Target frequency for the movement control loop

# Type definitions
FullBodyPose = Tuple[NDArray[np.float32], Tuple[float, float], float]  # (head_pose_4x4, antennas, body_yaw)

_HEAD_TEST_DURATION_S = 1.2
_HEAD_TEST_SETTLE_TIMEOUT_S = 1.0
_SETTLED_ERROR_RAD = math.radians(2)
_SETTLED_HOLD_S = 0.2
_VOICE_TRIAL_STEP_RAD = math.radians(5)
# Existing body-assist axis travel and its neck release band (see _apply_head_tracking).
# Operator decision (2026-12-06): turn to any direction (was ±57°, 1.0 rad). The body stops at ±110° so body plus
# the 48.7° head yaw stays well below ±180°: the head can face ±159° (the ~87° camera then sees straight behind)
# while every world yaw stays unambiguous (no ±180° wrap). Live 15:38: above ~110° the base crept at ~1°/s and the
# turn faulted orient_not_following, so the limit stays inside the range the base follows at speed.
_BODY_YAW_LIMIT_RAD = math.radians(110)
# Live 2026-12-07 13:51: the behind-me mirror turn drove the body toward 110°, the base slowed near the limit
# and the turn faulted orient_not_following. The mirror search keeps the body to 90° and lets the head cover
# the rest on the body (operator decision 2026-12-07).
_MIRROR_BODY_LIMIT_RAD = math.radians(90)
_AHEAD_OR_BEHIND_RAD = math.radians(12)  # A wake heard this close to the current gaze, with no face: behind.
# A coordinated wake turn pauses (no new writes) through a WebRTC keyframe stall this short; longer ends it.
# Microphone bearing is a few degrees off; accept the caller's face this far past the committed gaze.
_HANDOFF_MARGIN_RAD = math.radians(15)
# A coordinated voice turn is regulated by measured feedback, like face tracking is by the camera: its
# body command may lead the measured body by at most this much, so it advances only as fast as the
# hardware follows (~0.32 s WiFi/daemon/servo delay measured at 16:39). Below the 3° tracking-error gate.
_ORIENT_LEAD_RAD = math.radians(5)  # Operator-approved 2026-12-06 (was 2.5°): ~2x faster, 6° instant error stop.
_ORIENT_ERROR_STOP_RAD = math.radians(6)  # Coordinated turn: instant stop on this measured-vs-submitted error.
# Natural gaze shift: the neck leads the turn by up to this much, then the body follows and re-centres it.
_ORIENT_NECK_LEAD_RAD = math.radians(25)
# Curiosity display on a wake: antennas wiggle, then sway while looking around. Measured antennas must match
# a recent command (servo lag) within this tolerance.
_ANTENNA_WIGGLE_RAD = math.radians(18)
_ANTENNA_WIGGLE_HZ = 1.2
_ANTENNA_WIGGLE_S = 1.6
_ANTENNA_SWAY_RAD = math.radians(10)
_ANTENNA_SWAY_HZ = 0.5
_ANTENNA_RATE_RAD_S = math.radians(150)
_ANTENNA_TOLERANCE_RAD = math.radians(4)
# Ear-perk: the antenna on the voice side turns further outward, toward the sound.
_ANTENNA_PERK_RAD = math.radians(14)
# Head cock (roll only, no pitch or height change) toward the voice while searching. The head holds roll
# ~2.4° short of a command (deadband, 2026-12-05 18:31), so during the gesture (tilting, holding, unwinding)
# the tilt check allows 4° (operator-approved 2026-12-06); outside it the 2° check is unchanged.
_HEAD_COCK_ROLL_RAD = math.radians(9)
_HEAD_COCK_RATE_RAD_S = math.radians(8)
_HEAD_COCK_LEVEL_RAD = math.radians(3)  # A re-centre levels a start roll (or pitch) larger than this.
_RECENTER_PITCH_RATE_RAD_S = math.radians(10)  # Face tracking can leave the head pitched ~30°; level it gently.
_HEAD_COCK_TILT_TOLERANCE_RAD = math.radians(4)
# While the command waits on the robot, the measured pose must keep progressing.
_ORIENT_PROGRESS_RAD = math.radians(0.5)
_ORIENT_STALL_S = 1.0
_ORIENT_HEAD_LEAD_RAD = math.radians(5)  # Head-on-body pacing: clears the ~3° Stewart response threshold.
_RECENTER_THRESHOLD_RAD = math.radians(10)  # Re-centre between interactions when body or neck is further off.
# Operator decision (2026-12-06): a Wi-Fi gap in motor feedback during a committed turn is not a motion
# fault. The robot finishes its last submitted target, nothing new is written until feedback returns, and
# the fresh pose is then re-verified by every envelope and error check. Longer gaps end the turn quietly.
_FEEDBACK_GAP_GRACE_S = 3.0
# A lost SDK connection (a command that never reached the robot) is the only fault that clears itself,
# and only through the same verified-recovery check as the operator's Clear (fresh feedback after the
# fault, motors enabled, stationary over two samples). Stalls, pose and tracking faults still wait for
# the operator. User decision 2026-12-07.
_AUTO_CLEAR_FAULTS = frozenset({"sdk_set_target_failed"})
_AUTO_CLEAR_PROBE_S = 0.5  # Spacing between the two stationary samples (clear_motion_fault needs 0.3–2 s).
_SCAN_STALL_S = 0.8  # The head made no progress for this long near the bearing: start looking around.
_SCAN_STALL_RAD = math.radians(10)
# While parked and listening the head settles ~2-3° under load (live 13:06:35 reset the listener twice).
_LISTEN_POSE_TOLERANCE_RAD = math.radians(4)
# Neck-height ratchet (live 2026-12-08: commanded z -4.4 → -8.8 → -15.0 → -16.9 mm over one session): each ARM
# took the *measured* height, which sags under load, as the height to hold. ARM now keeps the height it last
# commanded while the measured head is only sagging below it by at most this much; a larger drop, any rise
# (a hand lift) or a fault re-adopts the measured height. The startup settle / wake-up commands the upright
# neutral height (0 mm); that becomes the held height, and STOP or a mode change returns to it, so the head is
# restored upright on every launch and stays there. Height is not part of the tilt check, and only height is
# restored (rotation stays measured so every existing pose check is unchanged).
_ARM_HEIGHT_SAG_TOLERANCE_M = 0.006
_ARM_HEIGHT_RISE_TOLERANCE_M = 0.0015
_WAKE_WINDOW_S = 6.0  # A wake must be submitted within this time of its speech start (doa_shadow lookback).
_FACE_LOST_SEEN_S = 3.0  # Fresh detection frames without the face before tracking ends.
_FACE_LOST_CAP_S = 15.0  # Camera stall cap: end tracking even without frames.
_FRAME_RUN_GAP_S = 0.5  # A longer pause between detection frames restarts the absence count.
# Natural voice finding: on a wake the head lifts upright and looks slightly up with a curious tilt toward
# the sound; at the sound bearing without a face it looks around. Negative pitch looks up.
_CURIOUS_PITCH_RAD = math.radians(-8)
_CURIOUS_ROLL_RAD = math.radians(6)
_SCAN_PITCH_RAD = math.radians(-12)
_POSTURE_RATE_RAD_S = math.radians(6)  # Pitch/roll slew: the robot lags ~0.5 s and overshoots faster slews.
_POSTURE_LIFT_S = 2.5  # A sunk head rises to the neutral height over this time.
_POSTURE_HISTORY_S = 1.0  # Measured tilt may match any command from this window (measured lag ~0.5 s).
_SCAN_OFFSET_RAD = math.radians(14)
# Coordinated mode: the body follows the gaze sooner, so the head stays nearly straight on the body.
_NECK_ASSIST_ON_RAD = math.radians(12)
_NECK_ASSIST_OFF_RAD = math.radians(4)
# ARM preflight outcomes a startup auto-arm may retry (no motion was commanded).
_PREFLIGHT_REJECTIONS = frozenset(
    {"arm_preflight_rejected", "sdk_microphone_not_ready", "trial_envelope_outside_limits"}
)
_SCAN_DWELL_S = 1.6
_SCAN_RATE_RAD_S = math.radians(15)
_SCAN_PACE_RAD = math.radians(
    4
)  # Look-around commands stay this close to the measured head (overcomes ~5° servo lag; < 6° stop).


@dataclass
class _VoiceTrial:
    start: FullBodyPose
    start_yaw: float
    camera_fresh: Callable[[float], bool]
    deadline: float
    listen_at: float
    speech_at: float | None = None
    wake_at: float | None = None
    controller_configured: bool = False
    face_id: int | None = None
    settled_since: float | None = None
    error_since: float | None = None
    last_log_at: float = float("-inf")
    side: int = 0  # +1 robot's left, -1 robot's right; set once by the wake.
    target_yaw: float | None = None  # Committed world gaze yaw.
    body_target: float | None = None  # Coordinated body yaw target; None keeps the body fixed.
    body_error_since: float | None = None
    orient_test: bool = False  # Synthetic turn at ARM (no voice) for coordinated-motion validation.
    recenter: bool = False  # Continuous mode: return body and head to centre before listening again.
    progress_at: float | None = None
    progress_pose: tuple[float, float] | None = None  # Measured (head yaw, body yaw) at last progress.
    posture: tuple[float, float] | None = None  # Commanded (pitch, roll) after the wake.
    posture_at: float | None = None
    posture_history: list[tuple[float, NDArray[np.float64]]] = field(default_factory=list)  # (t, tilt row).
    scan_started: float | None = None  # Looking around at the sound bearing (no face yet).
    scan_at: float | None = None  # Last look-around step.
    antenna_cmd: tuple[float, float] | None = None  # Last commanded antennas (curiosity display).
    antenna_at: float | None = None
    antenna_history: list[tuple[float, tuple[float, float]]] = field(default_factory=list)
    cock: float = 0.0  # Commanded head-cock roll offset (head frame) relative to the ARM tilt.
    cock_at: float | None = None
    cock_used: bool = False  # The gesture commanded a tilt in this trial: the tilt check allows 4°.
    gap_since: float | None = None  # Motor feedback has been missing since (Wi-Fi gap ride-through).
    level_pitch: float = 0.0  # Re-centre pitch correction applied so far (levels a head tracking left tilted).
    progress_yaw: float | None = None  # Measured yaw at the last real progress toward the bearing.
    heard_yaw: float | None = None  # World bearing first heard (before limits), for the front/back mirror search.
    mirror_tried: bool = False  # The array cannot tell front from back: the mirror bearing was searched too.


@dataclass
class _HeadSmokeTest:
    start: FullBodyPose
    start_yaw: float
    target_head: NDArray[np.float32]
    target_yaw: float
    started_at: float
    pose_epoch: float
    read_pose: Callable[[float], MeasuredHeadPose | None]
    camera_fresh: Callable[[float], bool]
    progress: float = 0.0
    error_since: float | None = None
    settled_since: float | None = None


def _curious_posture_enabled() -> bool:
    """Head lift and curious tilt during a woken turn (off: the head deadband trips the tilt check)."""
    return os.getenv("REACHY_MINI_VOICE_CURIOUS_POSTURE", "0").strip().lower() in {"1", "true", "on", "yes"}


def _tilt_matches(
    trial: _VoiceTrial, measured: NDArray[np.float64], now: float, tolerance: float = _SETTLED_ERROR_RAD
) -> bool:
    """Check the measured head tilt (yaw-free) is within 2° of a recent commanded tilt.

    The third row of a head rotation is the world vertical in head coordinates, so it carries pitch and roll
    but not yaw (yaw is bounded separately). Commands from the last 1.0 s count, covering feedback lag
    while the posture slews; a held posture is compared with its own command, as before.
    """
    row = np.asarray(measured[2, :3], dtype=np.float64)
    recent = [tilt for at, tilt in trial.posture_history if now - at <= _POSTURE_HISTORY_S] or [
        trial.posture_history[-1][1]
    ]
    return any(float(np.dot(row, tilt)) >= math.cos(tolerance) for tilt in recent)


def _antennas_match(trial: _VoiceTrial, measured: tuple[float, float], now: float) -> bool:
    """Check measured antennas are within tolerance of a recent commanded pair (covers servo lag)."""
    recent = [cmd for at, cmd in trial.antenna_history if now - at <= _POSTURE_HISTORY_S] or [
        trial.antenna_history[-1][1]
    ]
    return any(all(abs(m - c) <= _ANTENNA_TOLERANCE_RAD for m, c in zip(measured, cmd, strict=True)) for cmd in recent)


def _tracking_error_gate(error: float, now: float, since: float | None) -> tuple[float | None, bool]:
    if error <= math.radians(3):
        return None, False
    since = now if since is None else since
    return since, error > math.radians(6) or now - since >= 0.2


class BreathingMove(Move):  # type: ignore
    """Breathing move with interpolation to neutral and then continuous breathing patterns."""

    def __init__(
        self,
        interpolation_start_pose: NDArray[np.float32],
        interpolation_start_antennas: Tuple[float, float],
        interpolation_duration: float = 1.0,
    ):
        """Initialize breathing move.

        Args:
            interpolation_start_pose: 4x4 matrix of current head pose to interpolate from
            interpolation_start_antennas: Current antenna positions to interpolate from
            interpolation_duration: Duration of interpolation to neutral (seconds)

        """
        self.interpolation_start_pose = interpolation_start_pose
        self.interpolation_start_antennas = np.array(interpolation_start_antennas)
        self.interpolation_duration = interpolation_duration

        # Neutral positions for breathing base
        self.neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self.neutral_antennas = np.array([-0.1745, 0.1745])  # ~10° offset to reduce shaking

        # Breathing parameters
        self.breathing_z_amplitude = 0.005  # 5mm gentle breathing
        self.breathing_frequency = 0.1  # Hz (6 breaths per minute)
        self.antenna_sway_amplitude = np.deg2rad(15)  # 15 degrees
        self.antenna_frequency = 0.5  # Hz (faster antenna sway)

    @property
    def duration(self) -> float:
        """Duration property required by official Move interface."""
        return float("inf")  # Continuous breathing (never ends naturally)

    def evaluate(self, t: float) -> tuple[NDArray[np.float64] | None, NDArray[np.float64] | None, float | None]:
        """Evaluate breathing move at time t."""
        if t < self.interpolation_duration:
            # Phase 1: Interpolate to neutral base position
            interpolation_t = t / self.interpolation_duration

            # Interpolate head pose
            head_pose = linear_pose_interpolation(
                self.interpolation_start_pose,
                self.neutral_head_pose,
                interpolation_t,
            )

            # Interpolate antennas
            antennas_interp = (
                1 - interpolation_t
            ) * self.interpolation_start_antennas + interpolation_t * self.neutral_antennas
            antennas = antennas_interp.astype(np.float64)

        else:
            # Phase 2: Breathing patterns from neutral base
            breathing_time = t - self.interpolation_duration

            # Gentle z-axis breathing
            z_offset = self.breathing_z_amplitude * np.sin(2 * np.pi * self.breathing_frequency * breathing_time)
            head_pose = create_head_pose(x=0, y=0, z=z_offset, roll=0, pitch=0, yaw=0, degrees=True, mm=False)

            # Antenna sway (opposite directions)
            antenna_sway = self.antenna_sway_amplitude * np.sin(2 * np.pi * self.antenna_frequency * breathing_time)
            antennas = np.array([antenna_sway, -antenna_sway], dtype=np.float64)

        # Return in official Move interface format: (head_pose, antennas_array, body_yaw)
        return (head_pose, antennas, 0.0)


def clone_full_body_pose(pose: FullBodyPose) -> FullBodyPose:
    """Create a deep copy of a full body pose tuple."""
    head, antennas, body_yaw = pose
    return (head.copy(), (float(antennas[0]), float(antennas[1])), float(body_yaw))


@dataclass
class MovementState:
    """State tracking for the movement system."""

    # Primary move state
    current_move: Move | None = None
    move_start_time: float | None = None
    last_activity_time: float = 0.0

    # Status flags
    last_primary_pose: FullBodyPose | None = None

    def update_activity(self) -> None:
        """Update the last activity time."""
        self.last_activity_time = time.monotonic()


@dataclass
class LoopFrequencyStats:
    """Track rolling loop frequency statistics."""

    mean: float = 0.0
    m2: float = 0.0
    min_freq: float = float("inf")
    count: int = 0
    last_freq: float = 0.0
    potential_freq: float = 0.0

    def reset(self) -> None:
        """Reset accumulators while keeping the last potential frequency."""
        self.mean = 0.0
        self.m2 = 0.0
        self.min_freq = float("inf")
        self.count = 0


class MovementManager:
    """Coordinate sequential moves and robot output at 60 Hz.

    Responsibilities:
    - Own a real-time loop that samples the current primary move (if any) and calls
      `set_target` exactly once per tick.
    - Start an idle `BreathingMove` after `idle_inactivity_delay` when not
      listening and no moves are queued.
    - Expose thread-safe APIs so other threads can enqueue moves or mark activity
      without touching internal state.

    Timing:
    - All elapsed-time calculations rely on `time.monotonic()` through `self._now`
      to avoid wall-clock jumps.
    - The loop attempts 60 Hz

    Concurrency:
    - External threads communicate via `_command_queue` messages.
    """

    def __init__(
        self,
        current_robot: ReachyMini,
        tracking_settings: TrackingSettings | None = None,
        *,
        supervised_shadow: bool = False,
        supervised_head_test: bool = False,
        stationary: bool = False,
        supervised_voice_trial: bool = False,
        no_startup_motion: bool = False,
        coordinated_body: bool = False,
        trial_step_rad: float | None = None,
        orient_test_rad: float | None = None,
        continuous_follow_voice: bool = False,
        startup_wake: bool = False,
    ):
        """Initialize movement manager.

        ``coordinated_body`` limits head yaw relative to the body instead of the room, so the existing
        body-assist axis extends gaze reach. ``trial_step_rad`` caps one supervised turn (default 5°).
        ``orient_test_rad`` turns the gaze by that signed amount at ARM, without voice, to validate
        coordinated body and head motion.
        """
        step = _VOICE_TRIAL_STEP_RAD if trial_step_rad is None else float(trial_step_rad)
        if not 0 < step <= math.radians(180) or (step > _VOICE_TRIAL_STEP_RAD and not coordinated_body):
            raise ValueError("Supervised trial step must be in (0, 90°]; above 5° requires coordinated body motion")
        if orient_test_rad is not None and (
            not coordinated_body or not supervised_voice_trial or not 0 < abs(orient_test_rad) <= step
        ):
            raise ValueError("Orient test requires a supervised coordinated trial and a nonzero angle within the step")
        self._coordinated_body = coordinated_body
        self._trial_step_rad = step
        self._orient_test_rad = orient_test_rad
        if continuous_follow_voice and not (coordinated_body and supervised_voice_trial):
            raise ValueError("Continuous Follow Voice requires the coordinated supervised trial path")
        # Re-arm the same supervised trial after every turn, handoff or verified hold (no per-turn ARM).
        self._continuous = continuous_follow_voice
        self._tracking_gap_since: float | None = None
        self._tracking_gap_long = False  # Logged once per long feedback gap during face tracking.
        # Auto-armed continuous Follow Voice wakes and settles the robot before the worker starts.
        self._startup_wake = bool(startup_wake and continuous_follow_voice)
        self._rearm_callables: tuple[Callable[[float], bool], Callable[[float], bool]] | None = None
        self._rearm_at = 0.0
        self._detection_frame_at = float("-inf")  # Latest fresh face-detection frame (any result).
        self._detection_run_start = float("-inf")  # First frame of the current gap-free run of frames.
        self._redirect_speech_at: float | None = None  # A wake heard during gaze tracking re-arms for it.
        self._skip_recenter_once = False  # A failed re-centre listens from where it stopped instead.
        self._arm_height_m: float | None = None  # Height the last Follow Voice ARM held (see the ratchet note).
        # Upright height commanded by the startup settle / wake-up; STOP and mode changes return to it.
        self._arm_height_baseline_m: float | None = None
        self._voice_trial_generation = 0
        self._fault_clear_probe: tuple[float, float, float] | None = None
        self._auto_clear_at = float("-inf")  # Last automatic recovery check after a lost connection.
        self.current_robot = current_robot
        self.supervised_shadow = supervised_shadow or supervised_head_test or stationary
        self._stationary = stationary
        self._no_startup_motion = no_startup_motion
        self._awaiting_first_operator_aim = no_startup_motion
        self.supervised_voice_trial = supervised_voice_trial
        self._voice_trial: _VoiceTrial | None = None
        self._voice_trial_yaw_bounds: tuple[float, float] | None = None
        self._voice_trial_result = "awaiting_arm" if supervised_voice_trial else "disabled"
        self._supervised_head_test = supervised_head_test and not stationary
        self._head_smoke_test: _HeadSmokeTest | None = None
        self._head_smoke_result = "awaiting_trigger" if self._supervised_head_test else "disabled"
        self._head_smoke_stop = threading.Event()
        self._head_tracking = False
        self._exclusive_group_gaze = False
        self._operator_mode: str | None = None
        self._operator_offscreen = False
        self._motor_gate = "unknown"
        self._robot_side_hold_ready = False
        self._motor_gate_sample_at = float("-inf")
        self._gaze_rejection: str | None = None
        self._control_write_failed = False
        self._sdk_control_recovered_at = float("-inf")
        self._read_motion_feedback: Callable[[float], MeasuredHeadPose | None] | None = None
        self._motion_feedback_epoch: float | None = None
        self._motion_fault: str | None = None
        self._motion_fault_at = float("-inf")
        self._motion_hold: str | None = None
        self._daemon_stop_submitted = False
        self._applied_camera_aim: tuple[int, float, float, float] | None = None
        self.tracking_settings = tracking_settings or TrackingSettings()
        # With coordinated body motion the head is bounded relative to the body (see _apply_head_tracking).
        self._tracking_yaw = TrackingAxis(
            self.tracking_settings,
            self.tracking_settings.yaw_limit + (_BODY_YAW_LIMIT_RAD if coordinated_body else 0.0),
        )
        self._tracking_pitch = TrackingAxis(self.tracking_settings, self.tracking_settings.pitch_limit)
        self._tracking_roll = TrackingAxis(self.tracking_settings, math.pi)
        self._tracking_observation: tuple[int, float, float, float] | None = None
        self._tracking_person: int | None = None
        self._tracking_seen = 0.0
        self._tracking_generation = 0
        self._tracking_active = False
        self._group_glance: GlanceLease | None = None
        self._group_glance_cancelled_at = float("-inf")
        self._tracking_applied_person: int | None = None
        self._gaze_mode = "holding"
        self._settle_until = 0.0
        self._search_started = 0.0
        self._search_targets: deque[float] = deque()
        self._search_neck_yaw = 0.0
        self._base_assisting = False
        self._tracking_body = TrackingAxis(
            TrackingSettings(kp=2.0, max_speed=0.3, max_acceleration=0.6), _BODY_YAW_LIMIT_RAD
        )
        self._orient_body_target: float | None = None
        self._orient_neck = 0.0
        self._orient_yaw_target: float | None = None
        self._orient_head_phase = False
        self._voice_trial_graduated = False  # Coordinated handoff continued into normal face tracking.
        self._voice_trial_face_id: int | None = None  # The face the last wake turn handed off to.
        self._voice_trial_body_bounds: tuple[float, float] | None = None
        self._tracking_tick: float | None = None
        self._tracking_resume_after = 0.0
        self._awaiting_post_gesture_aim = False
        # Sentinel person id + deadline for offscreen voice aims (same controller as faces).
        self._voice_orient_person_id = -2
        self._voice_orient_deadline = 0.0
        # One wake → at most one committed voice turn until cancel / face handoff / timeout.
        self._voice_orient_turn_active = False
        self._offscreen_measured_yaw: Callable[[], float | None] | None = None
        self._offscreen_camera_at = float("-inf")
        self._offscreen_error_since: float | None = None
        self._voice_settled_since: float | None = None
        self._gesture_transition: tuple[Move, float, FullBodyPose] | None = None

        # Single timing source for durations
        self._now = time.monotonic

        # Movement state
        self.state = MovementState()
        self.state.last_activity_time = self._now()
        neutral_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
        self.state.last_primary_pose = (neutral_pose, (0.0, 0.0), 0.0)

        # Move queue (primary moves)
        self.move_queue: deque[Move] = deque()

        # Configuration
        self.idle_inactivity_delay = 0.3  # seconds
        self.target_frequency = CONTROL_LOOP_FREQUENCY_HZ
        self.target_period = 1.0 / self.target_frequency

        self._stop_event = threading.Event()
        self._lifecycle_lock = threading.RLock()
        self._thread: threading.Thread | None = None
        self._is_listening = False
        self._is_speaking = False
        self._last_commanded_pose: FullBodyPose = clone_full_body_pose(self.state.last_primary_pose)
        self._last_gaze_command: tuple[int, float, float] | None = None
        self._listening_antennas: Tuple[float, float] = self._last_commanded_pose[1]
        self._antenna_unfreeze_blend = 1.0
        self._antenna_blend_duration = 0.4  # seconds to blend back after listening
        self._last_listening_blend_time = self._now()
        self._breathing_active = False  # true when breathing move is running or queued
        self._listening_debounce_s = 0.15
        self._last_listening_toggle_time = self._now()
        self._last_set_target_err = 0.0
        self._set_target_err_interval = 1.0  # seconds between error logs
        self._set_target_err_suppressed = 0

        # Cross-thread signalling
        self._command_queue: "Queue[Tuple[str, Any]]" = Queue()

        self._shared_state_lock = threading.Lock()
        self._shared_last_activity_time = self.state.last_activity_time
        self._shared_is_listening = self._is_listening
        self._status_lock = threading.Lock()
        self._freq_stats = LoopFrequencyStats()
        self._freq_snapshot = LoopFrequencyStats()

    def queue_move(self, move: Move) -> None:
        """Queue a primary move to run after the currently executing one.

        Thread-safe: the move is enqueued via the worker command queue so the
        control loop remains the sole mutator of movement state.
        """
        self._command_queue.put(("queue_move", move))

    def request_head_smoke_test(
        self,
        read_pose: Callable[[float], MeasuredHeadPose | None],
        camera_fresh: Callable[[float], bool],
    ) -> None:
        """Queue one supervised head-only test for the motion worker to validate."""
        if self._head_smoke_result == "awaiting_trigger":
            self._head_smoke_stop.clear()
        self._command_queue.put(("head_smoke_test", (read_pose, camera_fresh)))

    def request_voice_trial_arm(
        self,
        camera_fresh: Callable[[float], bool],
        microphone_ready: Callable[[float], bool],
    ) -> None:
        """Prepare one trial after the local operator verifies physical safeguards."""
        self._command_queue.put(("voice_trial_arm", (camera_fresh, microphone_ready)))

    def retry_voice_trial_preflight(self) -> None:
        """Let a startup auto-arm try again after a preflight rejection (never after a motion fault)."""
        self._command_queue.put(("voice_trial_preflight_retry", None))

    def trial_accepts_wake(self, speech_at: float, *, reserve: bool = False) -> bool:
        """Allow only the first speech interval begun after the listening window opens.

        A reserved utterance that produced no committed wake within its wake window (e.g. its sound bearing
        was rejected) no longer blocks the next one.
        """
        with self._status_lock:
            trial = self._voice_trial
            if (
                trial is not None
                and trial.wake_at is None
                and trial.speech_at is not None
                and speech_at > trial.speech_at
                and self._now() > trial.speech_at + _WAKE_WINDOW_S
            ):
                trial.speech_at = None
            if (
                trial is None
                or trial.wake_at is not None
                or not trial.listen_at < speech_at <= self._now() < trial.deadline
                or trial.speech_at not in {None, speech_at}
            ):
                return False
            if reserve:
                trial.speech_at = speech_at
            return True

    def _coordinated_turn_plan(
        self,
        start_yaw: float,
        start_body: float,
        target_yaw: float,
        body_goal: float | None = None,
        body_limit: float = _BODY_YAW_LIMIT_RAD,
    ) -> tuple[float, float] | None:
        """Return (body target, gaze target) for a coordinated turn, or None if it cannot move toward it.

        The body carries the turn inside the existing ±57° limit with the head held at its ARM angle to the
        body. Past the body limit the head continues on the body, within the existing head-to-body limit,
        using the face-tracking head controller (see ``_apply_head_tracking``). ``body_goal`` fixes the body
        target (re-centring).
        """
        neck_limit = min(self.tracking_settings.yaw_limit, HEAD_BODY_YAW_LIMIT_RAD)
        neck_keep = start_yaw - start_body
        if abs(neck_keep) > neck_limit:
            return None
        body = body_goal if body_goal is not None else target_yaw - neck_keep
        body = max(-body_limit, min(body_limit, body))
        yaw = max(body - neck_limit, min(body + neck_limit, target_yaw))
        if body_goal is not None:
            moves = max(abs(body - start_body), abs(yaw - start_yaw)) > _SETTLED_ERROR_RAD
        else:
            moves = math.copysign(1.0, target_yaw - start_yaw) * (yaw - start_yaw) > _SETTLED_ERROR_RAD
        return (body, yaw) if moves else None

    def _coordinated_body_target(self, start_yaw: float, start_body: float, target_yaw: float) -> float | None:
        """Return the body yaw for a coordinated turn, or None if the body cannot move toward the target.

        The body alone carries the turn inside the existing ±57° limit. The head rides on it at its ARM angle
        to the body, so the Stewart head does not move relative to the body (its 2–3° servo residual would
        otherwise consume the tracking-error margin). Beyond the body limit, the gaze stops short.
        """
        neck_keep = start_yaw - start_body
        if abs(neck_keep) > min(self.tracking_settings.yaw_limit, HEAD_BODY_YAW_LIMIT_RAD):
            return None
        body = max(-_BODY_YAW_LIMIT_RAD, min(_BODY_YAW_LIMIT_RAD, target_yaw - neck_keep))
        side = math.copysign(1.0, target_yaw - start_yaw)
        return body if side * (body - start_body) > _SETTLED_ERROR_RAD else None

    def _trial_endpoint_ok(self, feedback: MeasuredHeadPose, target_yaw: float) -> bool:
        """Check one supervised endpoint against the existing yaw, body and head-to-body limits."""
        assert feedback.body_yaw is not None
        if self._coordinated_body:
            return self._coordinated_turn_plan(feedback.yaw, feedback.body_yaw, target_yaw) is not None
        return (
            abs(target_yaw) <= self.tracking_settings.yaw_limit
            and abs(target_yaw - feedback.body_yaw) <= HEAD_BODY_YAW_LIMIT_RAD
        )

    def _commit_trial_turn_locked(self, trial: _VoiceTrial, yaw_c: float, now: float, hold: float) -> bool:
        """Fix the side, envelope and (coordinated) body target of the one supervised turn. Status lock held."""
        side = 1 if yaw_c > trial.start_yaw else -1
        if not trial.recenter and trial.heard_yaw is None:
            trial.heard_yaw = yaw_c
        if not trial.recenter:
            yaw_c = trial.start_yaw + side * min(abs(yaw_c - trial.start_yaw), self._trial_step_rad)
        start_body = trial.start[2]
        plan = (
            self._coordinated_turn_plan(
                trial.start_yaw,
                start_body,
                yaw_c,
                body_goal=0.0 if trial.recenter else None,
                body_limit=_MIRROR_BODY_LIMIT_RAD if trial.mirror_tried else _BODY_YAW_LIMIT_RAD,
            )
            if self._coordinated_body
            else None
        )
        body_target = plan[0] if plan is not None else None
        if (not trial.recenter and side * (yaw_c - trial.start_yaw) <= 0) or (self._coordinated_body and plan is None):
            self._finish_voice_trial("wake_did_not_resolve_to_side", now)
            return False
        rigid_end = yaw_c
        if plan is not None:
            rigid_end = cast(float, body_target) + (trial.start_yaw - start_body)  # Body phase: head held on the body.
            yaw_c = plan[1]  # Head phase continues on the body to the reachable gaze.
            if trial.recenter:
                side = 1 if yaw_c > rigid_end else -1
        trial.side, trial.target_yaw, trial.body_target = side, yaw_c, body_target
        far = yaw_c
        if body_target is not None and not trial.orient_test and not trial.recenter:
            # Let the caller's face be acquired a little past the bearing; the head stays within its
            # limit of the (bounded) body, which itself never passes the planned body target.
            neck_limit = min(self.tracking_settings.yaw_limit, HEAD_BODY_YAW_LIMIT_RAD)
            far = yaw_c + side * _HANDOFF_MARGIN_RAD
            far = max(body_target - neck_limit, min(body_target + neck_limit, far))
        self._voice_trial_yaw_bounds = (min(trial.start_yaw, far, rigid_end), max(trial.start_yaw, far, rigid_end))
        self._voice_trial_body_bounds = (
            (min(start_body, body_target), max(start_body, body_target))
            if body_target is not None
            else (start_body, start_body)
        )
        if body_target is not None:
            self._orient_body_target, self._orient_neck = body_target, trial.start_yaw - start_body
            self._orient_yaw_target, self._orient_head_phase = yaw_c, False
        trial.wake_at, trial.deadline = now, now + hold
        self._voice_trial_result = "seeking"
        logger.info(
            "Supervised Follow Voice %s side=%s commanded yaw %.2f° from ARM yaw %.2f°; body %.2f° -> %s",
            "orient test" if trial.orient_test else "re-centre" if trial.recenter else "wake",
            "LEFT" if side > 0 else "RIGHT",
            math.degrees(yaw_c),
            math.degrees(trial.start_yaw),
            math.degrees(start_body),
            "fixed" if body_target is None else f"{math.degrees(body_target):.2f}°",
        )
        return True

    def _install_voice_observation_locked(
        self,
        pid: int,
        yaw_c: float,
        pitch_c: float,
        now: float,
        hold: float,
        measured_yaw: Callable[[], float | None] | None,
        frame_at: float | None,
    ) -> None:
        """Hand one committed world-yaw target to the existing face controller. Status lock held."""
        self._tracking_person = pid
        self._tracking_seen = now
        self._voice_orient_deadline = now + hold
        self._voice_orient_turn_active = True
        self._offscreen_measured_yaw = measured_yaw if frame_at is not None else None
        self._offscreen_camera_at = frame_at if frame_at is not None else float("-inf")
        self._offscreen_error_since = None
        self._voice_settled_since = None
        self._tracking_observation = (pid, yaw_c, pitch_c, now if frame_at is None else frame_at)
        self._group_glance = None

    def _coordinated_hold_s(self, trial: _VoiceTrial, yaw_c: float) -> float:
        """Allow the feedback-regulated turn to finish, plus the existing 2 s search window."""
        plan = self._coordinated_turn_plan(
            trial.start_yaw,
            trial.start[2],
            yaw_c,
            body_goal=0.0 if trial.recenter else None,
            body_limit=_MIRROR_BODY_LIMIT_RAD if trial.mirror_tried else _BODY_YAW_LIMIT_RAD,
        )
        body_target, gaze = plan if plan is not None else (trial.start[2], yaw_c)
        body_travel = abs(body_target - trial.start[2])
        head_travel = abs(gaze - (body_target + trial.start_yaw - trial.start[2]))
        travel = body_travel + head_travel
        # Feedback regulation limits progress to about lead / transport delay (~7°/s); plan for 0.1 rad/s.
        # Full range (body ±57° plus the head on the body) can take ~25 s at feedback-paced speed.
        return min(45.0, 2.0 + travel / 0.1 + 1.0)  # A turn to behind (~170°) at feedback pace.

    def _graduate_voice_trial_locked(self, now: float) -> None:
        """Continue a settled coordinated face handoff as normal face tracking. Status lock held.

        The trial envelope ends; the existing face controller, body assist (±57°), feedback-epoch,
        motor-gate and stale-aim safeguards keep running. A lost face holds the last pose.
        """
        trial, self._voice_trial = self._voice_trial, None
        if trial is not None and trial.posture is not None:
            # Face tracking continues from the posture the turn ended in, without a jump.
            self._tracking_pitch.reset(trial.posture[0])
            self._tracking_roll.reset(trial.posture[1])
        self._voice_trial_graduated = True
        self._voice_trial_face_id = (
            trial.face_id if trial is not None and trial.face_id is not None else self._tracking_person
        )
        self._voice_trial_result = "face_tracking"
        # The multiparty gaze policy (one person, several, crowd) owns the gaze through the same face
        # tracking controller; a new wake from elsewhere redirects it (request_voice_redirect).
        self._operator_mode, self._operator_offscreen, self._exclusive_group_gaze = "social", False, True
        self._clear_voice_orient_locked()
        measured = self._fresh_motion_feedback(now)
        logger.info(
            "Supervised Follow Voice handoff settled on face=%s; continuing with group gaze tracking "
            "(measured yaw %s body %s)",
            trial.face_id if trial is not None else None,
            round(math.degrees(measured.yaw), 2) if measured is not None else None,
            round(math.degrees(measured.body_yaw), 2)
            if measured is not None and measured.body_yaw is not None
            else None,
        )

    @property
    def audio_orients_wake(self) -> bool:
        """A supervised coordinated wake is submitted from the audio decision, without waiting for a frame."""
        return self._coordinated_body and self.supervised_voice_trial

    def voice_plan_limits(self) -> dict[str, float]:
        """Planner limits matching this worker, so the detector's pre-check never rejects a reachable wake."""
        if not self._coordinated_body:
            return {}
        return {
            "yaw_limit_rad": float(self.tracking_settings.yaw_limit) + _BODY_YAW_LIMIT_RAD,
            "max_step_rad": self._trial_step_rad,
            "side_step_limit_rad": min(self._trial_step_rad, math.radians(45)),
        }

    def _auto_clear_connection_fault(self, now: float) -> None:
        """Clear a lost-connection fault once verified recovery passes. Runs on the movement thread."""
        if self._motion_fault not in _AUTO_CLEAR_FAULTS or now - self._auto_clear_at < _AUTO_CLEAR_PROBE_S:
            return
        self._auto_clear_at = now
        fault = self._motion_fault
        if self.clear_motion_fault() == "cleared":
            logger.info("Connection back: motion fault %s cleared automatically after verified recovery", fault)

    def clear_motion_fault(self) -> str:
        """Clear a latched motion fault on explicit operator request, only after verified recovery.

        Recovery means: fresh measured feedback with joints, motors enabled, and the robot stationary at
        its measured hold (two samples 0.3 s apart within 0.5°). Continuous Follow Voice may then re-arm.
        """
        with self._status_lock:
            if self._motion_fault is None:
                return "no_fault"
            now = self._now()
            if self._motor_gate != "enabled":
                return f"daemon_motors_{self._motor_gate}"
            sample = self._fresh_motion_feedback(now)
            if sample is None or sample.body_yaw is None or sample.timestamp <= self._motion_fault_at:
                return "feedback_not_recovered"
            previous = self._fault_clear_probe
            self._fault_clear_probe = (now, sample.yaw, sample.body_yaw)
            if previous is None or not 0.3 <= now - previous[0] <= 2.0:
                return "verifying_stationary"
            if max(abs(sample.yaw - previous[1]), abs(sample.body_yaw - previous[2])) > math.radians(0.5):
                return "robot_still_moving"
            logger.info("Operator cleared motion fault %s after verified recovery", self._motion_fault)
            self._motion_fault = self._gaze_rejection = None
            self._motion_hold = None
            self._fault_clear_probe = None
            self._motion_feedback_epoch = sample.feedback_epoch
            self._rearm_at = now
            return "cleared"

    @property
    def voice_trial_generation(self) -> int:
        """Count of armed listening windows; the detector resets its per-wake state when it changes."""
        return self._voice_trial_generation

    def _continuous_rearm(self, now: float) -> None:
        """Listen again after a turn, a lost face or a verified hold. Runs on the movement thread."""
        with self._status_lock:
            if self._voice_trial is None and self._voice_trial_graduated:
                observation = self._tracking_observation
                # "Left the view" is judged on frames that arrived: 3 s of gap-free fresh detections
                # without the face. A camera stall delays the decision (the head holds) up to a 15 s cap.
                if observation is not None and (
                    self._detection_frame_at - max(observation[3], self._detection_run_start) <= _FACE_LOST_SEEN_S
                    and now - observation[3] <= _FACE_LOST_CAP_S
                ):
                    return
                # The caller left the view: hold the last face-tracking target and listen again.
                self._voice_trial_graduated = False
                self._head_tracking = self._exclusive_group_gaze = False
                self._operator_mode = "off"
                self._tracking_observation = self._tracking_person = None
                self._voice_trial_result = "face_lost"
                logger.info("Follow Voice lost the face; listening again")
        if not self._continuous or self._rearm_callables is None:
            return
        with self._status_lock:
            if self._voice_trial is not None or now < self._rearm_at:
                return
            if self._motion_fault is not None:
                # Only a lost connection clears itself (_auto_clear_connection_fault); every other
                # motion fault waits for the operator's clear_motion_fault().
                return
            self._rearm_at = now + 1.0
            self._voice_trial_result = "awaiting_arm"
        self._handle_command("voice_trial_arm", self._rearm_callables, now)

    def request_voice_redirect(self, speech_at: float) -> bool:
        """End gaze tracking for a wake heard from elsewhere and listen again, accepting that speech.

        Only after a handoff in continuous mode and without a motion fault. The next ARM skips the
        re-centre and keeps the speech that started before it opened; every safety gate of ARM and of
        the wake (fresh feedback, reliable bearing, envelope) still applies.
        """
        with self._status_lock:
            now = self._now()
            if not (
                self._continuous
                and self._rearm_callables is not None
                and self._voice_trial is None
                and self._voice_trial_graduated
                and self._motion_fault is None
                and now - _WAKE_WINDOW_S < speech_at <= now
            ):
                return False
            self._voice_trial_graduated = False
            self._head_tracking = self._exclusive_group_gaze = False
            self._operator_mode = "off"
            self._tracking_observation = self._tracking_person = None
            self._voice_trial_result = "voice_redirect"
            self._redirect_speech_at = speech_at
            self._rearm_at = now
        logger.info("Follow Voice heard a new wake during gaze tracking; re-arming to turn toward it")
        return True

    def _voice_trial_phase(self) -> str | None:
        """Name what Follow Voice is doing, for the dashboard."""
        trial = self._voice_trial
        if trial is None:
            return "tracking" if self._voice_trial_graduated else None
        if trial.recenter:
            return "recentering"
        if trial.wake_at is None:
            return "listening"
        if trial.face_id is not None:
            return "acquiring_face"
        return "looking_around" if trial.scan_started is not None else "turning_to_voice"

    @property
    def voice_trial_face_id(self) -> int | None:
        """The face the last coordinated wake turn handed off to (the caller)."""
        return self._voice_trial_face_id

    @property
    def voice_trial_graduated(self) -> bool:
        """Report whether a coordinated handoff is continuing as face tracking."""
        return self._voice_trial_graduated

    def voice_search_deadline(self) -> float | None:
        """Deadline of the committed supervised wake turn, for matching the caller's face."""
        with self._status_lock:
            trial = self._voice_trial
            return trial.deadline if trial is not None and trial.wake_at is not None and not trial.recenter else None

    def _measured_head_yaw(self) -> float | None:
        sample = self._fresh_motion_feedback(self._now())
        return sample.yaw if sample is not None else None

    def _finish_voice_trial(self, result: str, now: float, *, request_hold: bool = True) -> None:
        """Disarm permanently for this launch. Caller holds the status lock."""
        trial, self._voice_trial = self._voice_trial, None
        self._voice_trial_result = result
        if result == "operator_stop":
            self._arm_height_m = self._arm_height_baseline_m  # STOP: back to the upright startup height.
        if (
            trial is not None
            and trial.recenter
            and self._continuous
            and request_hold
            and not result.startswith(("daemon_motors", "sdk_set_target_failed", "movement_worker_stopped"))
        ):
            # Operator decision (2026-12-06): an unattended return to centre that does not track cleanly
            # (servo lag, head sag) is not a motion fault. Stop there and listen from that pose.
            request_hold = False
            self._skip_recenter_once = True
            logger.info("Follow Voice re-centre ended (%s); listening from the current pose without a fault", result)
        if trial is not None and trial.wake_at is not None and request_hold and self._motion_fault is None:
            self._latch_motion_fault(result, now)
        self._operator_mode = "off"
        self._head_tracking = self._operator_offscreen = self._exclusive_group_gaze = False
        self._tracking_generation += 1
        self._tracking_observation = self._tracking_person = self._group_glance = None
        self._clear_voice_orient_locked()
        self._last_gaze_command = None
        measured = self._fresh_motion_feedback(now)
        last = self._last_commanded_pose[0]
        logger.info(
            "Supervised Follow Voice ended result=%s face=%s submitted_yaw_deg=%.2f measured_yaw_deg=%s",
            result,
            trial.face_id if trial is not None else None,
            math.degrees(math.atan2(float(last[1, 0]), float(last[0, 0]))),
            round(math.degrees(measured.yaw), 2) if measured is not None else None,
        )

    def clear_move_queue(self) -> None:
        """Stop the active move and discard any queued primary moves.

        Thread-safe: executed by the worker thread via the command queue.
        """
        if self._supervised_head_test:
            self._head_smoke_stop.set()
        self._command_queue.put(("clear_queue", None))

    def set_moving_state(self, duration: float) -> None:
        """Mark the robot as actively moving for the provided duration.

        Legacy hook used by goto helpers to keep inactivity and breathing logic
        aware of manual motions. Thread-safe via the command queue.
        """
        self._command_queue.put(("set_moving_state", duration))

    def is_idle(self) -> bool:
        """Return True when the robot has been inactive longer than the idle delay."""
        with self._shared_state_lock:
            last_activity = self._shared_last_activity_time
            listening = self._shared_is_listening

        if listening:
            return False

        return (
            not self.supervised_shadow
            and self._operator_mode not in {"off", "shadow"}
            and self._now() - last_activity >= self.idle_inactivity_delay
        )

    def set_listening(self, listening: bool) -> None:
        """Enable or disable listening mode without touching shared state directly.

        While listening:
        - Antenna positions are frozen at the last commanded values.
        - Blending is reset so that upon unfreezing the antennas return smoothly.
        - Idle breathing is suppressed.

        Thread-safe: the change is posted to the worker command queue.
        """
        with self._shared_state_lock:
            if self._shared_is_listening == listening:
                return
        self._command_queue.put(("set_listening", listening))

    def set_head_tracking(self, enabled: bool) -> bool:
        """Start or stop following the user's face; thread-safe via the command queue."""
        if self._operator_mode is not None or self.supervised_shadow:
            return False
        self._command_queue.put(("set_head_tracking", enabled))
        return True

    def set_exclusive_group_gaze(self, enabled: bool) -> None:
        """Give the group selector sole gaze authority on the movement worker."""
        self._command_queue.put(("exclusive_group_gaze", enabled))

    def request_gaze_mode(self, mode: str, *, offscreen: bool = False) -> None:
        """Queue an atomic ownership change on the sole movement writer."""
        requested_at = self._now()
        self.clear_tracking_aim()
        self._command_queue.put(("operator_gaze_mode", (mode, offscreen, requested_at)))

    def set_motion_feedback_source(self, read: Callable[[float], MeasuredHeadPose | None]) -> None:
        """Use measured SDK feedback for speech-directed motor sessions."""
        self._read_motion_feedback = read

    def _fresh_motion_feedback(self, now: float) -> MeasuredHeadPose | None:
        read = self._read_motion_feedback
        sample = read(now) if read is not None else None
        if sample is None or not 0 <= now - sample.timestamp <= HEAD_POSE_MAX_SKEW_S:
            return None
        if sample.body_yaw is None or sample.antennas is None:
            return None
        return sample

    def _motion_feedback_rejection(self, now: float) -> str | None:
        if self._motion_feedback_epoch is None:
            return None
        if self._motor_gate != "enabled":
            return f"daemon_motors_{self._motor_gate}"
        sample = self._fresh_motion_feedback(now)
        return (
            "stale_head_feedback" if sample is None or sample.feedback_epoch != self._motion_feedback_epoch else None
        )

    def _rebaseline_pre_wake_feedback(self, now: float) -> bool:
        """Adopt a new feedback epoch only while an armed trial has commanded nothing.

        Before a wake the trial writes no target, so a link gap is not a motion event.
        The caller still runs ``_voice_trial_pose``, which ends the trial unless the
        fresh measured pose matches the ARM pose within the settled tolerance.
        Caller holds the status lock.
        """
        trial = self._voice_trial
        if trial is None or trial.wake_at is not None or now >= trial.deadline:
            return False
        sample = self._fresh_motion_feedback(now)
        if sample is None:
            return False
        logger.info(
            "Supervised Follow Voice feedback epoch %.3f -> %.3f before any wake; re-verifying ARM pose",
            self._motion_feedback_epoch,
            sample.feedback_epoch,
        )
        self._motion_feedback_epoch = sample.feedback_epoch
        return True

    def _request_daemon_stop(self) -> None:
        # Stops SDK playback/goto tasks. It cannot retract an already accepted servo goal.
        try:
            self.current_robot.client.send_command(StopMoveCmd())
        except Exception:
            logger.warning("Could not submit daemon trajectory stop", exc_info=True)
        else:
            self._daemon_stop_submitted = True

    def _arm_start_head(self, measured: NDArray[np.float64]) -> NDArray[np.float32]:
        """ARM start pose: the measured pose, with the previously held height while the head only sagged."""
        head = np.asarray(measured, dtype=np.float32).copy()
        held = self._arm_height_m
        z = float(head[2, 3])
        if held is None or not math.isfinite(z):
            return head
        sag = held - z
        if -_ARM_HEIGHT_RISE_TOLERANCE_M <= sag <= _ARM_HEIGHT_SAG_TOLERANCE_M:
            if abs(sag) > 1e-4:
                logger.info(
                    "Follow Voice ARM keeps the held height %.1f mm (measured %.1f mm, sag %.1f mm)",
                    held * 1000,
                    z * 1000,
                    sag * 1000,
                )
            head[2, 3] = held
        else:
            logger.info(
                "Follow Voice ARM adopts the measured height %.1f mm (held %.1f mm: posture changed)",
                z * 1000,
                held * 1000,
            )
        return head

    def _latch_motion_fault(self, reason: str, now: float) -> None:
        """Invalidate the active movement session. Caller holds the status lock."""
        self._motion_fault = self._gaze_rejection = reason
        self._motion_fault_at = now
        self._arm_height_m = None  # After a fault the next ARM starts from the measured posture.
        self._motion_hold = "waiting_for_verified_feedback"
        self._daemon_stop_submitted = False
        self._tracking_generation += 1
        self._tracking_observation = self._tracking_person = self._group_glance = None
        self._last_gaze_command = None
        self._clear_voice_orient_locked()
        self._head_tracking = self._operator_offscreen = False
        self._tracking_active = self._base_assisting = False
        self._tracking_tick = self._gesture_transition = None
        self._search_targets.clear()
        self._handle_command("clear_queue", None, now)
        self._request_daemon_stop()
        if self._voice_trial is not None:
            self._finish_voice_trial(reason, now, request_hold=False)

    def _hold_after_motion_fault(self, now: float) -> None:
        if self._motion_hold != "waiting_for_verified_feedback" or self._motor_gate != "enabled":
            return
        if self.supervised_voice_trial and now - self._motion_fault_at > HEAD_POSE_MAX_SKEW_S:
            self._motion_hold = "hold_unavailable_during_trial"
            return
        sample = self._fresh_motion_feedback(now)
        if sample is None or sample.timestamp <= self._motion_fault_at:
            return
        if not self._daemon_stop_submitted:
            self._request_daemon_stop()
            if not self._daemon_stop_submitted:
                self._motion_hold = "hold_submission_failed"
                return
            sample = self._fresh_motion_feedback(self._now())
            if sample is None or sample.timestamp <= self._motion_fault_at:
                return
        bounds = self._voice_trial_yaw_bounds
        if bounds is not None and not bounds[0] - 1e-7 <= sample.yaw <= bounds[1] + 1e-7:
            self._motion_hold = "hold_outside_trial_envelope"
            return
        assert sample.antennas is not None and sample.body_yaw is not None
        try:
            self.current_robot.set_target(head=sample.matrix, antennas=sample.antennas, body_yaw=sample.body_yaw)
        except Exception:
            self._motion_hold = "hold_submission_failed"
            logger.warning("Could not submit measured-position hold", exc_info=True)
        else:
            self._motion_hold = "hold_submitted_unverified"
            pose = (sample.matrix.astype(np.float32), sample.antennas, sample.body_yaw)
            self._last_commanded_pose = self.state.last_primary_pose = pose

    def _read_motor_gate(self, now: float) -> None:
        self._motor_gate_sample_at = now
        self._robot_side_hold_ready = False
        try:
            status = self.current_robot.client.get_status(wait=False)
            backend = status.backend_status
            if status.state != "running" or backend is None or getattr(backend, "ready", True) is False:
                self._motor_gate = "unavailable"
            else:
                mode = backend.motor_control_mode.value
                self._motor_gate = mode if isinstance(mode, str) else "unknown"
                stats = getattr(backend, "control_loop_stats", None)
                lease = stats.get("sdk_target_lease") if isinstance(stats, dict) else None
                self._robot_side_hold_ready = isinstance(lease, dict) and (
                    lease.get("protocol") == 2
                    and lease.get("state") == "CONTROL_HEALTHY"
                    and lease.get("manual_recovery_required") is False
                )
        except (AttributeError, AssertionError, TimeoutError, RuntimeError, OSError):
            self._motor_gate = "unknown"

    def clear_tracking_aim(self, *, preserve_offscreen: bool = False) -> None:
        """Drop a published aim without changing the active tracking mode."""
        with self._status_lock:
            if preserve_offscreen and self._operator_offscreen and self._voice_orient_turn_active:
                return
            if preserve_offscreen and self._voice_trial is None and self._voice_trial_graduated:
                # After a handoff, a camera gap or a missed detection is not "the caller left":
                # _continuous_rearm decides that from 3 s without a face, and tracking ignores stale aims.
                return
            self._tracking_generation += 1
            self._tracking_observation = None
            self._tracking_person = None
            self._group_glance = None
            self._clear_voice_orient_locked()

    def note_detection_frame(self, captured_at: float) -> None:
        """Record that a fresh camera frame was run through face detection, whatever it found."""
        with self._status_lock:
            if captured_at > self._detection_frame_at:
                if captured_at - self._detection_frame_at > _FRAME_RUN_GAP_S:
                    # Frames resumed after a gap: absence is counted only from here.
                    self._detection_run_start = captured_at
                self._detection_frame_at = captured_at

    def refresh_offscreen_camera(self, captured_at: float) -> None:
        """Extend only the camera freshness of an existing audio target."""
        with self._status_lock:
            now = self._now()
            if (
                self._operator_offscreen
                and self._voice_orient_turn_active
                and now < self._voice_orient_deadline
                and self._offscreen_camera_at < captured_at <= now
                and now - self._offscreen_camera_at <= self._offscreen_camera_gap_limit()
            ):
                self._offscreen_camera_at = captured_at

    def _audio_orient_active(self) -> bool:
        """Return True when a woken coordinated turn is steered by the sound bearing and motor feedback, not by frames.

        Vision only acquires the face (handoff) asynchronously; camera stalls delay acquisition but
        must not stop or pause a turn whose measured motion stays inside the verified envelope.
        """
        trial = self._voice_trial
        return (
            self._coordinated_body
            and trial is not None
            and trial.wake_at is not None
            and not trial.orient_test
            and trial.face_id is None
        )

    def _offscreen_camera_gap_limit(self) -> float:
        """Camera age never expires an audio-oriented turn; its deadline and motor feedback do."""
        if self._audio_orient_active():
            return math.inf
        return self.tracking_settings.stale_after

    def head_tracking_enabled(self) -> bool:
        """Return whether face tracking of the head is enabled."""
        with self._status_lock:
            return self._head_tracking

    def request_face_search(self) -> None:
        """Request one base sweep when the robot is not already following someone."""
        self._command_queue.put(("search_for_face", None))

    def current_tracking_yaw(self) -> float:
        """Best-effort current world yaw used as the voice-orient step origin."""
        with self._status_lock:
            if self._tracking_active:
                return float(self._tracking_yaw.position)
            pose = self._last_commanded_pose
        if pose is None:
            try:
                head = self.current_robot.get_current_head_pose()
            except Exception:
                return 0.0
        else:
            head = pose[0]
        return float(math.atan2(float(head[1, 0]), float(head[0, 0])))

    def cancel_voice_orient(self) -> None:
        """Immediate stop for voice-driven gaze (face-follow may continue)."""
        self._command_queue.put(("cancel_voice_orient", None))

    def publish_world_gaze(
        self,
        yaw: float,
        pitch: float = 0.0,
        *,
        hold_s: float = 2.0,
        max_step_rad: float | None = None,
        person_id: int | None = None,
        offscreen_frame_at: float | None = None,
        offscreen_speech_at: float | None = None,
        offscreen_wake_deadline: float | None = None,
        offscreen_measured_yaw: Callable[[], float | None] | None = None,
        dry_run: bool = False,
        wake_side: int | None = None,
        nobody_in_view: bool = False,
    ) -> dict[str, Any]:
        """Publish a bounded world-yaw step (offscreen voice) via the face controller.

        Reuses TrackingAxis speed/accel/limit clamps. Does not add a second motor
        writer. ``person_id`` defaults to the voice sentinel (``-2``); the next
        real face observation clears the voice hold. One committed turn per wake
        until cancel / face handoff / hold timeout. A dry run validates without
        installing an observation.
        """
        from reachy_mini_conversation_app.attention.voice_orient_policy import plan_clamped_voice_yaw

        result: dict[str, Any] = {"ok": False, "published": False}
        if not all(math.isfinite(float(v)) for v in (yaw, pitch, hold_s)):
            result["decision"] = "reject_nonfinite"
            return result
        yaw_lim = float(self.tracking_settings.yaw_limit)
        pitch_lim = float(self.tracking_settings.pitch_limit)
        hold = max(0.5, min(4.0, float(hold_s)))
        pid = int(self._voice_orient_person_id if person_id is None else person_id)
        legacy_yaw = self.current_tracking_yaw() if offscreen_frame_at is None else 0.0
        with self._status_lock:
            now = self._now()
            trial = self._voice_trial if self.supervised_voice_trial and not dry_run else None
            if (
                self.supervised_voice_trial
                and not dry_run
                and (
                    trial is None
                    or trial.wake_at is not None
                    or now >= trial.deadline
                    or offscreen_speech_at is None
                    or offscreen_speech_at <= trial.listen_at
                    or offscreen_speech_at != trial.speech_at
                    or offscreen_frame_at is None
                )
            ):
                result["decision"] = "reject_supervised_wake_gate"
                return result
            if wake_side is not None and offscreen_frame_at is None:
                result["decision"] = "reject_side_step_without_wake"
                return result
            if dry_run and (offscreen_frame_at is None or self._operator_mode not in {"off", "shadow"}):
                result["decision"] = "reject_shadow_mode_required"
                return result
            if not dry_run and self._motion_fault is not None:
                result["decision"] = "reject_motion_fault_latched"
                return result
            if self._control_write_failed:
                result["decision"] = "reject_sdk_control_unavailable"
                return result
            if offscreen_frame_at is not None:
                if offscreen_wake_deadline is not None and now > offscreen_wake_deadline:
                    result["decision"] = "reject_expired_wake"
                    return result
                if offscreen_speech_at is not None and offscreen_speech_at <= self._sdk_control_recovered_at:
                    result["decision"] = "reject_wake_before_sdk_control_recovery"
                    return result
                if not dry_run and (not self._operator_offscreen or self._motor_gate != "enabled"):
                    result["decision"] = "reject_offscreen_gate_closed"
                    return result
                if (
                    not 0 <= now - offscreen_frame_at <= self.tracking_settings.stale_after
                    or self.group_gaze_motion_busy()
                ):
                    result["decision"] = "reject_stale_camera_or_gesture"
                    return result
                measured = offscreen_measured_yaw() if offscreen_measured_yaw is not None else None
                if measured is None or not math.isfinite(measured):
                    result["decision"] = "reject_stale_head_feedback"
                    return result
                current = measured
                body_yaw = self._last_commanded_pose[2]
            elif self._exclusive_group_gaze or self._operator_mode is not None:
                result["decision"] = "reject_group_gaze_owns_motion"
                return result
            else:
                current = legacy_yaw
                body_yaw = None
            if not dry_run and not self._head_tracking:
                result["decision"] = "reject_tracking_off"
                return result
            # Only the explicitly authorized wake path may replace a visual aim.
            if (
                offscreen_frame_at is None
                and self._tracking_person is not None
                and self._tracking_person > 0
                and now - self._tracking_seen < 0.5
                and self._tracking_observation is not None
                and self._tracking_observation[0] > 0
            ):
                result["decision"] = "reject_face_follow_priority"
                return result
            if self._voice_orient_turn_active and now < self._voice_orient_deadline:
                result["decision"] = "reject_one_turn_already_active"
                return result
            coordinated = self._coordinated_body and trial is not None
            side_sweep = min(self._trial_step_rad, math.radians(45))
            if coordinated and wake_side is not None:
                # Side-only evidence: sweep the full side step; the caller's face hands off whenever it appears.
                yaw = current + wake_side * side_sweep
            plan = plan_clamped_voice_yaw(
                current_yaw_rad=current,
                proposed_world_yaw_rad=float(yaw),
                max_step_rad=self._trial_step_rad if trial is not None else max_step_rad,
                # Coordinated reach and head-to-body limits are checked against the planned body target.
                yaw_limit_rad=yaw_lim + _BODY_YAW_LIMIT_RAD if coordinated else yaw_lim,
                body_yaw_rad=None if coordinated else body_yaw,
                wake_side=wake_side,
                # A side-only wake may turn the body toward that side as far as a bearing wake could.
                side_step_limit_rad=side_sweep if coordinated else None,
            )
            result.update(plan)
            if not plan["ok"]:
                return result
            if dry_run:
                result["decision"] = "shadow_target_validated"
                return result
            yaw_c = float(plan["commanded_yaw_rad"])
            if (
                trial is not None
                and coordinated
                and wake_side is None
                and not trial.mirror_tried
                and nobody_in_view
                and abs(yaw_c - current) < _AHEAD_OR_BEHIND_RAD
            ):
                # Live 2026-12-07 14:00: "Hey Reachy" read as straight ahead with nobody in view (a face in
                # front would have been matched), so the caller is behind; the array cannot tell front from
                # back. Turn around within the mirror body cap instead of ending without a turn.
                behind_side = 1.0 if yaw_c >= current else -1.0
                reach = (
                    _MIRROR_BODY_LIMIT_RAD
                    + min(self.tracking_settings.yaw_limit, HEAD_BODY_YAW_LIMIT_RAD)
                    - math.radians(5)
                )
                trial.heard_yaw, trial.mirror_tried = yaw_c, True
                yaw_c = max(-reach, min(reach, current + behind_side * math.pi))
                logger.info(
                    "Follow Voice heard the wake straight ahead with nobody in view; turning around to %.0f°",
                    math.degrees(yaw_c),
                )
            if trial is not None:
                # Positive yaw turns toward the robot's left. The wake fixes one side of the envelope.
                side = 1 if yaw_c > trial.start_yaw else -1
                if side * (yaw_c - current) <= 0:
                    self._finish_voice_trial("wake_did_not_resolve_to_side", now)
                    result.update(ok=False, decision="wake_did_not_resolve_to_side")
                    return result
                if coordinated:
                    hold = self._coordinated_hold_s(trial, yaw_c)
                if not self._commit_trial_turn_locked(trial, yaw_c, now, hold):
                    result.update(ok=False, decision="wake_did_not_resolve_to_side")
                    return result
                assert trial.target_yaw is not None
                yaw_c = trial.target_yaw
                result.update(
                    commanded_yaw_rad=yaw_c,
                    commanded_yaw_deg=math.degrees(yaw_c),
                    step_rad=yaw_c - current,
                    step_deg=math.degrees(yaw_c - current),
                )
            pitch_c = max(-pitch_lim, min(pitch_lim, float(pitch)))
            self._install_voice_observation_locked(
                pid,
                yaw_c,
                pitch_c,
                now,
                hold,
                offscreen_measured_yaw,
                offscreen_frame_at,
            )
        self.state.update_activity()
        result["published"] = True
        result["decision"] = "published_step"
        logger.info(
            "MovementManager voice-orient proposed=%.3f commanded=%.3f (%.1f°) step=%.1f° hold=%.1fs limit=%.2f",
            float(yaw),
            yaw_c,
            math.degrees(yaw_c),
            math.degrees(float(plan["step_rad"])),
            hold,
            yaw_lim,
        )
        return result

    def _clear_voice_orient_locked(self) -> None:
        """Caller must hold ``_status_lock``."""
        self._voice_orient_deadline = 0.0
        self._voice_orient_turn_active = False
        self._offscreen_measured_yaw = None
        self._offscreen_camera_at = float("-inf")
        self._offscreen_error_since = None
        self._voice_settled_since = None
        self._orient_body_target = None
        self._orient_yaw_target, self._orient_head_phase = None, False
        if self._tracking_observation is not None and self._tracking_observation[0] == self._voice_orient_person_id:
            self._tracking_observation = None
            if self._tracking_person == self._voice_orient_person_id:
                self._tracking_person = None

    def group_gaze_motion_busy(self) -> bool:
        """Report higher-priority gesture ownership without touching the robot."""
        move = self.state.current_move
        return move is not None and not isinstance(move, BreathingMove)

    def cancel_group_glance(self) -> None:
        """Invalidate an active glance and reject any late aim from that glance."""
        with self._status_lock:
            self._group_glance_cancelled_at = time.monotonic()
            if self._group_glance is not None:
                self._group_glance = None
                self._tracking_observation = None

    def adopt_visible_face(self, person: int, timestamp: float) -> bool:
        """Start face/group gaze tracking for someone already in view while Follow Voice listens.

        Operator decision (2026-12-06): seeing a person should start tracking without a wake. Only from the
        listening state of a continuous coordinated session (no wake reserved or committed, not re-centring,
        no motion fault) and on fresh, verified motor feedback. It then continues exactly like a settled wake
        handoff: the multiparty gaze policy (one person, several, crowd) owns the gaze through the existing
        face controller and limits; a wake from elsewhere redirects it; a lost face returns to listening.
        """
        with self._status_lock:
            now = self._now()
            trial = self._voice_trial
            reason = (
                "not_continuous"
                if not (self._continuous and self._coordinated_body)
                else "no_listening_trial"
                if trial is None
                else "wake_in_progress"
                if trial.wake_at is not None or trial.speech_at is not None
                else "recentering"
                if trial.recenter
                else "motion_fault"
                if self._motion_fault is not None
                else "tracking_off"
                if not self._head_tracking
                else "stale_face"
                if not 0 <= now - timestamp <= self.tracking_settings.stale_after
                else self._motion_feedback_rejection(now)
            )
            if reason is not None:
                if now - getattr(self, "_adopt_log_at", float("-inf")) >= 5.0:
                    self._adopt_log_at = now
                    logger.info("Follow Voice face adoption waiting: %s", reason)
                return False
            logger.info("Follow Voice sees face=%s while listening; starting gaze tracking without a wake", person)
            self._graduate_voice_trial_locked(now)
            self._voice_trial_face_id = person
            return True

    def update_tracking_world(
        self,
        person: int,
        yaw: float,
        timestamp: float,
        *,
        group_selected: bool = False,
        operator_mode: str | None = None,
    ) -> bool:
        """Aim face tracking at a remembered world bearing (a person now outside the camera view).

        Used while presenting to an audience the robot turned away from. The same gates as a face aim apply
        (tracking on, no motion fault, same gaze owner and mode, never during an unfinished voice turn), and the
        same controller, body (±57°) and neck limits move the robot. Pitch stays level.
        """
        if not math.isfinite(yaw) or not 0 <= self._now() - timestamp <= self.tracking_settings.stale_after:
            return False
        with self._status_lock:
            if (
                not self._head_tracking
                or self._motion_fault is not None
                or group_selected != self._exclusive_group_gaze
                or operator_mode != self._operator_mode
                or (self.supervised_voice_trial and not self._voice_trial_graduated)
            ):
                return False
            current = self._tracking_observation
            if current is not None and timestamp < current[3]:
                return False
            self._group_glance = None
            self._tracking_person = person
            self._tracking_seen = timestamp
            self._tracking_observation = (person, float(yaw), 0.0, timestamp)
            self._clear_voice_orient_locked()
            return True

    def update_tracking_faces(
        self,
        faces: list[tuple[int, float, float]],
        timestamp: float,
        captured_head: NDArray[np.float64] | None = None,
        preferred_person: int | None = None,
        *,
        group_glance: GlanceLease | None = None,
        group_selected: bool = False,
        operator_mode: str | None = None,
        matched_wake_caller: bool = False,
    ) -> None:
        """Publish a calibrated aim from the detector thread without commanding motion."""
        if not 0 <= self._now() - timestamp <= self.tracking_settings.stale_after:
            return
        with self._status_lock:
            if (
                not self._head_tracking
                or self._motion_fault is not None
                or not faces
                or group_selected != self._exclusive_group_gaze
                or operator_mode != self._operator_mode
            ):
                return
            generation = self._tracking_generation
            if self.supervised_voice_trial and not self._voice_trial_graduated:
                trial = self._voice_trial
                if (
                    trial is None
                    or trial.wake_at is None
                    or not matched_wake_caller
                    or timestamp <= trial.wake_at
                    or preferred_person is None
                    or trial.face_id not in {None, preferred_person}
                ):
                    return
            # While a voice search is active, prefer any newly visible face
            # (hand off from offscreen DoA to normal face centering).
            voice_searching = time.monotonic() < self._voice_orient_deadline
            selected = next((face for face in faces if face[0] == preferred_person), None)
            if group_selected and selected is None:
                return
            if selected is None and not voice_searching:
                selected = next((face for face in faces if face[0] == self._tracking_person), None)
            if selected is None:
                if (
                    not voice_searching
                    and self._tracking_person is not None
                    and self._tracking_person > 0
                    and timestamp - self._tracking_seen < 0.5
                ):
                    return
                selected = faces[0]
        person, u, v = selected
        # Projection uses SDK camera calibration and runs outside the control loop.
        projected_from = self.current_robot.get_current_head_pose()
        pose = self.current_robot.look_at_image(round(u), round(v), perform_movement=False)
        if captured_head is not None:
            # The detector finishes after the head has moved; anchor the ray to frame receipt.
            pose[:3, :3] = captured_head[:3, :3] @ projected_from[:3, :3].T @ pose[:3, :3]
        yaw = math.atan2(float(pose[1, 0]), float(pose[0, 0]))
        pitch = math.atan2(-float(pose[2, 0]), math.hypot(float(pose[0, 0]), float(pose[1, 0])))
        if not all(math.isfinite(value) for value in (yaw, pitch, timestamp)):
            logger.warning("Ignoring nonfinite face-tracking observation")
            return
        published = self._now()
        if not 0 <= published - timestamp <= self.tracking_settings.stale_after:
            return
        with self._status_lock:
            if group_glance is not None and (
                group_glance.started <= self._group_glance_cancelled_at
                or published >= group_glance.expires
                or self.group_gaze_motion_busy()
            ):
                return
            current = self._tracking_observation
            if (
                self._head_tracking
                and self._tracking_generation == generation
                and group_selected == self._exclusive_group_gaze
                and operator_mode == self._operator_mode
                and (current is None or timestamp >= current[3])
            ):
                if self.supervised_voice_trial and not self._voice_trial_graduated:
                    trial = self._voice_trial
                    if trial is None or published >= trial.deadline or person != preferred_person:
                        return
                    bounds = self._voice_trial_yaw_bounds
                    if trial.side == 0 or bounds is None:
                        return  # No visual handoff before the wake has chosen a side.
                    in_view_of_turn = bounds[0] <= yaw <= bounds[1]
                    if self._coordinated_body:
                        # Face tracking takes over from any face on the turn side that body+head can reach,
                        # including one at the corner of the frame; its own limits then center it.
                        reach = _BODY_YAW_LIMIT_RAD + min(self.tracking_settings.yaw_limit, HEAD_BODY_YAW_LIMIT_RAD)
                        in_view_of_turn = (
                            trial.side * (yaw - trial.start_yaw) >= -_HANDOFF_MARGIN_RAD and abs(yaw) <= reach
                        )
                    if not in_view_of_turn:
                        # The worker will terminate without writing the out-of-envelope visual target.
                        self._command_queue.put(("voice_trial_abort", "caller_outside_trial_envelope"))
                        return
                    trial.face_id = person
                    self._voice_trial_result = "face_handoff"
                    if self._coordinated_body:
                        # The caller's face is in view: hand the head to the existing camera-closed-loop face
                        # tracking now. Its moves are visual corrections, not the feedback-regulated turn.
                        self._graduate_voice_trial_locked(published)
                self._group_glance = group_glance
                self._tracking_person = person
                self._tracking_seen = timestamp
                self._tracking_observation = (person, yaw, pitch, timestamp)
                # Face acquisition ends the synthetic voice hold (handoff).
                self._clear_voice_orient_locked()

    def set_speaking(self, speaking: bool) -> None:
        """Record speaking state without interrupting face tracking."""
        self._command_queue.put(("set_speaking", speaking))

    def _poll_signals(self, current_time: float) -> None:
        """Apply queued commands."""
        while True:
            try:
                command, payload = self._command_queue.get_nowait()
            except Empty:
                break
            self._handle_command(command, payload, current_time)

    def _handle_command(self, command: str, payload: Any, current_time: float) -> None:
        """Handle a single cross-thread command."""
        if command == "voice_trial_preflight_retry":
            if (
                self._voice_trial is None
                and self._motion_fault is None
                and self._voice_trial_result in _PREFLIGHT_REJECTIONS
            ):
                self._voice_trial_result = "awaiting_arm"
            return
        if command == "voice_trial_arm":
            if not self.supervised_voice_trial or self._voice_trial_result != "awaiting_arm":
                return
            camera_fresh, microphone_ready = payload
            self._rearm_callables = payload
            self._voice_trial_result = "arm_preflight_rejected"
            self._read_motor_gate(current_time)
            feedback = self._fresh_motion_feedback(self._now())
            if (
                self.supervised_shadow
                or self._motor_gate != "enabled"
                or self._motion_fault is not None
                or self._control_write_failed
                or feedback is None
                # Coordinated turns are audio-oriented: listening does not wait for frames (vision only
                # acquires the face after the turn). Motor feedback stays mandatory.
                or (not self._coordinated_body and not camera_fresh(self._now()))
            ):
                logger.warning(
                    "Supervised Follow Voice arm requires fresh SDK feedback with motors already enabled%s",
                    "" if self._coordinated_body else " and a fresh camera",
                )
                return
            if not microphone_ready(self._now()):
                self._voice_trial_result = "sdk_microphone_not_ready"
                logger.warning("Supervised Follow Voice arm requires fresh SDK microphone PCM")
                return
            assert feedback.body_yaw is not None and feedback.antennas is not None
            # A wake chooses one side, so both endpoints must be inside the existing limits.
            # An orient test turns one known way, so only that endpoint is required.
            right_endpoint = feedback.yaw - self._trial_step_rad
            left_endpoint = feedback.yaw + self._trial_step_rad
            # A coordinated wake clamps its target to the reachable body+head range, so ARM only needs
            # room for a minimal turn to each side.
            probe = (
                min(self._trial_step_rad, _VOICE_TRIAL_STEP_RAD) if self._coordinated_body else self._trial_step_rad
            )
            endpoints = (
                (feedback.yaw + self._orient_test_rad,)
                if self._orient_test_rad is not None
                else (feedback.yaw - probe, feedback.yaw + probe)
            )
            # Continuous mode returns to centre before listening, so the next wake has range on both sides.
            redirect_at = self._redirect_speech_at
            if redirect_at is not None and self._now() - redirect_at >= _WAKE_WINDOW_S:
                redirect_at = self._redirect_speech_at = None
            recenter = (
                redirect_at is None
                and self._continuous
                and self._coordinated_body
                and self._orient_test_rad is None
                and not self._skip_recenter_once
                and max(abs(feedback.body_yaw), abs(feedback.yaw - feedback.body_yaw)) > _RECENTER_THRESHOLD_RAD
                and self._coordinated_turn_plan(feedback.yaw, feedback.body_yaw, 0.0, body_goal=0.0) is not None
            )
            # A redirect turns toward a heard wake; it needs room on at least one side (the wake's own
            # side is still checked by the turn plan before any write).
            room = any if redirect_at is not None or self._skip_recenter_once else all
            if not recenter and not room(self._trial_endpoint_ok(feedback, endpoint) for endpoint in endpoints):
                self._voice_trial_result = "trial_envelope_outside_limits"
                return
            start_head = self._arm_start_head(feedback.matrix)
            self._handle_command("trial_tracking", start_head, current_time)
            if not self._head_tracking:
                return
            self._handle_command("operator_exclusive", True, current_time)
            start = (start_head, feedback.antennas, feedback.body_yaw)
            self._arm_height_m = float(start_head[2, 3])
            with self._status_lock:
                self._last_commanded_pose = self.state.last_primary_pose = start
                self._motion_feedback_epoch = feedback.feedback_epoch
                self._operator_mode, self._operator_offscreen = "voice", True
                listen_at = self._now()
                if redirect_at is not None:
                    # Accept the redirecting utterance, which began before this window opened.
                    listen_at = min(listen_at, redirect_at - 1e-3)
                    self._redirect_speech_at = None
                trial = _VoiceTrial(
                    start,
                    feedback.yaw,
                    camera_fresh,
                    listen_at + (3600.0 if self._continuous else 15.0),
                    listen_at=listen_at,
                    orient_test=self._orient_test_rad is not None,
                    recenter=recenter,
                )
                self._voice_trial = trial
                self._skip_recenter_once = False
                self._voice_trial_yaw_bounds = (right_endpoint, left_endpoint)
                self._voice_trial_body_bounds = (feedback.body_yaw, feedback.body_yaw)
                self._voice_trial_result = "armed"
                self._voice_trial_generation += 1
                if recenter:
                    hold = self._coordinated_hold_s(trial, 0.0)
                    if self._commit_trial_turn_locked(trial, 0.0, listen_at, hold):
                        self._install_voice_observation_locked(
                            self._voice_orient_person_id,
                            0.0,
                            0.0,
                            listen_at,
                            hold,
                            self._measured_head_yaw,
                            listen_at,
                        )
                elif self._orient_test_rad is None:
                    logger.info("Supervised Follow Voice ready: listening for one wake from either side")
                else:
                    target = feedback.yaw + self._orient_test_rad
                    hold = self._coordinated_hold_s(trial, target)
                    if self._commit_trial_turn_locked(trial, target, listen_at, hold):
                        self._install_voice_observation_locked(
                            self._voice_orient_person_id,
                            target,
                            0.0,
                            listen_at,
                            hold,
                            self._measured_head_yaw,
                            listen_at,
                        )
        elif command == "voice_trial_abort":
            with self._status_lock:
                if self._voice_trial is not None:
                    self._finish_voice_trial(payload, current_time)
        elif command == "head_smoke_test":
            if not self._supervised_head_test or self._head_smoke_result != "awaiting_trigger":
                logger.warning("Head smoke test rejected: one supervised trigger required")
                return
            self._head_smoke_result = "preflight_rejected"
            self._read_motor_gate(current_time)
            if not self._robot_side_hold_ready:
                self._head_smoke_result = "robot_side_hold_unavailable"
                logger.warning("Head smoke test rejected: daemon-side control-loss hold is unavailable")
                return
            if (
                self._operator_mode != "off"
                or self._head_tracking
                or self._exclusive_group_gaze
                or self._motor_gate != "enabled"
                or self.state.current_move is not None
                or self.move_queue
                or self._control_write_failed
                or self._head_smoke_stop.is_set()
            ):
                logger.warning("Head smoke test rejected: worker must be idle, Off, connected and motor-enabled")
                return
            try:
                read_pose, camera_fresh = payload
                feedback = read_pose(current_time)
                if feedback is None or not camera_fresh(current_time):
                    raise ValueError("stale measured pose or SDK camera")
                head = np.asarray(feedback.matrix, dtype=np.float32)
                yaw = feedback.yaw
                step = math.radians(5) * (-1 if yaw > 0 else 1)
                if max(abs(yaw), abs(yaw + step)) > self.tracking_settings.yaw_limit:
                    raise ValueError("target outside existing yaw limit")
                c, s = math.cos(step), math.sin(step)
                smoke_target = head.copy()
                smoke_target[:3, :3] = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ head[:3, :3]
                _, antennas, body_yaw = self._last_commanded_pose
                if max(abs(yaw - body_yaw), abs(yaw + step - body_yaw)) > HEAD_BODY_YAW_LIMIT_RAD:
                    raise ValueError("test would exceed the existing head-to-body yaw limit")
                self._head_smoke_test = _HeadSmokeTest(
                    (head, antennas, body_yaw),
                    yaw,
                    smoke_target,
                    yaw + step,
                    current_time,
                    feedback.feedback_epoch,
                    read_pose,
                    camera_fresh,
                )
                self._head_smoke_result = "running"
                logger.info("Head smoke test started: measured_yaw=%.5f target_yaw=%.5f", yaw, yaw + step)
            except (AssertionError, RuntimeError, ValueError, OSError) as exc:
                logger.warning("Head smoke test rejected: %s", exc)
        elif command == "queue_move":
            if self._motion_fault is not None:
                return
            if self._supervised_head_test or self._stationary or self.supervised_voice_trial:
                logger.info("Primary move ignored during supervised diagnostics")
                return
            if isinstance(payload, Move):
                self.move_queue.append(payload)
                self.state.update_activity()
                duration = getattr(payload, "duration", None)
                if duration is not None:
                    try:
                        duration_str = f"{float(duration):.2f}"
                    except (TypeError, ValueError):
                        duration_str = str(duration)
                else:
                    duration_str = "?"
                logger.debug(
                    "Queued move with duration %ss, queue size: %s",
                    duration_str,
                    len(self.move_queue),
                )
            else:
                logger.warning("Ignored queue_move command with invalid payload: %s", payload)
        elif command == "clear_queue":
            if self._head_smoke_test is not None:
                self._head_smoke_stop.set()
            self.move_queue.clear()
            self.state.current_move = None
            self.state.move_start_time = None
            self._breathing_active = False
            logger.info("Cleared move queue and stopped current move")
        elif command == "set_moving_state":
            try:
                duration = float(payload)
            except (TypeError, ValueError):
                logger.warning("Invalid moving state duration: %s", payload)
                return
            self.state.update_activity()
        elif command == "mark_activity":
            self.state.update_activity()
        elif command == "set_listening":
            desired_state = bool(payload)
            now = self._now()
            if now - self._last_listening_toggle_time < self._listening_debounce_s:
                return
            self._last_listening_toggle_time = now

            if self._is_listening == desired_state:
                return

            self._is_listening = desired_state
            self._last_listening_blend_time = now
            if desired_state:
                # Freeze: snapshot current commanded antennas and reset blend
                self._listening_antennas = (
                    float(self._last_commanded_pose[1][0]),
                    float(self._last_commanded_pose[1][1]),
                )
                self._antenna_unfreeze_blend = 0.0
            else:
                # Unfreeze: restart blending from frozen pose
                self._antenna_unfreeze_blend = 0.0
            self.state.update_activity()
        elif command == "operator_gaze_mode":
            mode, offscreen, *request = payload
            physical = mode in {"face", "voice", "social"}
            if self.supervised_voice_trial:
                if not physical and self._voice_trial is not None:
                    self._handle_command("voice_trial_abort", "operator_stop", current_time)
                elif not physical and self._voice_trial_graduated:
                    with self._status_lock:
                        # End post-handoff face tracking with the existing measured-position hold.
                        self._voice_trial_graduated = False
                        self._voice_trial_result = "operator_stop"
                        self._operator_mode, self._head_tracking = "off", False
                        self._tracking_observation = self._tracking_person = None
                        if self._motion_fault is None:
                            self._latch_motion_fault("operator_stop", self._now())
                    logger.info("Follow Voice face tracking stopped by operator")
                return
            feedback_required = physical and (
                offscreen or mode in {"voice", "social"} or self._motion_fault is not None
            )
            self._read_motor_gate(current_time)
            with self._status_lock:
                if self._motion_feedback_epoch is not None and self._motion_fault is None:
                    now = self._now()
                    fault = self._motion_feedback_rejection(now) if physical else "operator_stop"
                    if fault is not None:
                        self._latch_motion_fault(fault, now)
            if physical and self._motion_fault is not None and (not request or request[0] <= self._motion_fault_at):
                return
            if physical and (self.supervised_shadow or self._motor_gate != "enabled"):
                reason = "supervised_shadow_lock" if self.supervised_shadow else f"daemon_motors_{self._motor_gate}"
                self._handle_command("operator_gaze_mode", ("off", False), current_time)
                self._gaze_rejection = reason
                return
            feedback = self._fresh_motion_feedback(self._now()) if feedback_required else None
            if feedback_required and (feedback is None or feedback.timestamp <= self._motion_fault_at):
                self._gaze_rejection = "stale_head_feedback"
                return
            self._gaze_rejection = self._motion_fault
            self._handle_command("operator_tracking", physical, current_time)
            if physical and not self._head_tracking:
                return
            self._handle_command("operator_exclusive", mode in {"voice", "social"}, current_time)
            self._operator_mode = mode
            self._arm_height_m = self._arm_height_baseline_m  # A mode change returns to the upright height.
            self._operator_offscreen = physical and offscreen
            self._motion_feedback_epoch = feedback.feedback_epoch if feedback is not None else None
            if physical:
                if self._motion_fault is not None:
                    assert feedback is not None and feedback.body_yaw is not None and feedback.antennas is not None
                    head = feedback.matrix.astype(np.float32)
                    self._last_commanded_pose = self.state.last_primary_pose = (
                        head,
                        feedback.antennas,
                        feedback.body_yaw,
                    )
                    self._sdk_control_recovered_at = current_time
                self._motion_fault = self._motion_hold = self._gaze_rejection = None
                self._control_write_failed = False
            if not physical:
                self._handle_command("clear_queue", None, current_time)
                self.state.last_primary_pose = clone_full_body_pose(self._last_commanded_pose)
        elif command in {"set_head_tracking", "operator_tracking", "trial_tracking"}:
            if command == "set_head_tracking" and (self._operator_mode is not None or self.supervised_voice_trial):
                return
            trial_tracking = command == "trial_tracking"
            enabled = True if trial_tracking else bool(payload)
            if enabled and self.supervised_shadow:
                return
            if self._head_tracking == enabled:
                return
            if trial_tracking:
                head = payload.astype(np.float32)
            else:
                try:
                    # The app must acquire sole tracking ownership before publishing targets.
                    self.current_robot.stop_head_tracking()
                    if enabled:
                        self.current_robot.disable_wobbling()
                        self.current_robot.set_automatic_body_yaw(False)
                    head = self.current_robot.get_current_head_pose() if enabled else self._last_commanded_pose[0]
                except Exception as e:
                    logger.warning("Head-tracking toggle failed: %s", e)
                    self._gaze_rejection = "daemon_tracking_release_failed"
                    if enabled:
                        return
                    head = self._last_commanded_pose[0]
            with self._status_lock:
                self._head_tracking = enabled
                self._tracking_generation += 1
                self._group_glance = None
                self._group_glance_cancelled_at = current_time
                self._tracking_observation = None
                self._tracking_person = None
                self._clear_voice_orient_locked()
            self._tracking_active = False
            self._base_assisting = False
            self._tracking_tick = None
            self._awaiting_post_gesture_aim = False
            self._gaze_mode = "settling" if enabled else "holding"
            self._settle_until = current_time + self.tracking_settings.settle_time
            self._search_targets.clear()
            self.state.last_primary_pose = (head.copy(), self._last_commanded_pose[1], self._last_commanded_pose[2])
            self._last_commanded_pose = clone_full_body_pose(self.state.last_primary_pose)
            if isinstance(self.state.current_move, BreathingMove):
                self.state.current_move = None
                self.state.move_start_time = None
                self._breathing_active = False
            logger.info(
                "MovementManager head face-follow %s (gaze_mode=%s)",
                "ON" if enabled else "OFF",
                self._gaze_mode,
            )
            self.state.update_activity()
        elif command in {"exclusive_group_gaze", "operator_exclusive"}:
            if command == "exclusive_group_gaze" and (self._operator_mode is not None or self.supervised_voice_trial):
                return
            if payload and self.supervised_shadow:
                return
            self._exclusive_group_gaze = bool(payload)
            self.clear_tracking_aim()
            self._tracking_active = self._base_assisting = False
            self._tracking_tick = None
            if self._exclusive_group_gaze:
                self._search_targets.clear()
                self._gaze_mode = "holding"
                if isinstance(self.state.current_move, BreathingMove):
                    self.state.current_move = None
                    self.state.move_start_time = None
                    self._breathing_active = False
                for move in tuple(self.move_queue):
                    if isinstance(move, BreathingMove):
                        try:
                            self.move_queue.remove(move)
                        except ValueError:
                            pass
        elif command == "search_for_face":
            if self._head_tracking and not self._exclusive_group_gaze and self._gaze_mode == "holding":
                self._gaze_mode = "settling"
                self._settle_until = current_time + self.tracking_settings.settle_time
        elif command == "cancel_voice_orient":
            with self._status_lock:
                self._clear_voice_orient_locked()
            logger.info("MovementManager voice-orient cancelled")
        elif command == "set_speaking":
            self._is_speaking = bool(payload)
        else:
            logger.warning("Unknown command received by MovementManager: %s", command)

    def _publish_shared_state(self) -> None:
        """Expose idle-related state for external threads."""
        with self._shared_state_lock:
            self._shared_last_activity_time = self.state.last_activity_time
            self._shared_is_listening = self._is_listening

    def _manage_move_queue(self, current_time: float) -> None:
        """Manage the primary move queue (sequential execution)."""
        if self.state.current_move is None or (
            self.state.move_start_time is not None
            and current_time - self.state.move_start_time >= self.state.current_move.duration
        ):
            if self.group_gaze_motion_busy():
                self._tracking_resume_after = current_time
            self.state.current_move = None
            self.state.move_start_time = None

            if self.move_queue:
                self.state.current_move = self.move_queue.popleft()
                self.state.move_start_time = current_time
                if self._head_tracking and not isinstance(self.state.current_move, BreathingMove):
                    self._gesture_transition = (
                        self.state.current_move,
                        current_time,
                        clone_full_body_pose(self._last_commanded_pose),
                    )
                    self.state.move_start_time += 0.5
                # Any real move cancels breathing mode flag
                self._breathing_active = isinstance(self.state.current_move, BreathingMove)
                logger.debug(f"Starting new move, duration: {self.state.current_move.duration}s")

    def _manage_breathing(self, current_time: float) -> None:
        """Manage automatic breathing when idle."""
        if (
            not self.supervised_shadow
            and self._operator_mode not in {"off", "shadow"}
            and not self._exclusive_group_gaze
            and self.state.current_move is None
            and not self.move_queue
            and not self._is_listening
            and not self._breathing_active
            and not self._head_tracking
        ):
            idle_for = current_time - self.state.last_activity_time
            if idle_for >= self.idle_inactivity_delay:
                try:
                    # These 2 functions return the latest available sensor data from the robot, but don't perform I/O synchronously.
                    # Therefore, we accept calling them inside the control loop.
                    _, current_antennas = self.current_robot.get_current_joint_positions()
                    current_head_pose = self.current_robot.get_current_head_pose()

                    self._breathing_active = True
                    self.state.update_activity()

                    breathing_move = BreathingMove(
                        interpolation_start_pose=current_head_pose,
                        interpolation_start_antennas=current_antennas,
                        interpolation_duration=1.0,
                    )
                    self.move_queue.append(breathing_move)
                    logger.debug("Started breathing after %.1fs of inactivity", idle_for)
                except Exception as e:
                    self._breathing_active = False
                    logger.error("Failed to start breathing: %s", e)

        if isinstance(self.state.current_move, BreathingMove) and self.move_queue:
            self.state.current_move = None
            self.state.move_start_time = None
            self._breathing_active = False
            logger.debug("Stopping breathing due to new move activity")

        if self.state.current_move is not None and not isinstance(self.state.current_move, BreathingMove):
            self._breathing_active = False

    def _get_primary_pose(self, current_time: float) -> FullBodyPose:
        """Get the primary full body pose from current move or neutral."""
        # When a primary move is playing, sample it and cache the resulting pose
        if self.state.current_move is not None and self.state.move_start_time is not None:
            move_time = max(0.0, current_time - self.state.move_start_time)
            head, antennas, body_yaw = self.state.current_move.evaluate(move_time)

            if head is None:
                head = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            if antennas is None:
                antennas = np.array([-0.1745, 0.1745])  # ~10° offset
            if body_yaw is None:
                body_yaw = 0.0

            antennas_tuple = (float(antennas[0]), float(antennas[1]))
            head_copy = head.copy()
            primary_full_body_pose = (
                head_copy,
                antennas_tuple,
                float(body_yaw),
            )

            self.state.last_primary_pose = clone_full_body_pose(primary_full_body_pose)
        # Otherwise reuse the last primary pose so we avoid jumps between moves
        elif self.state.last_primary_pose is not None:
            primary_full_body_pose = clone_full_body_pose(self.state.last_primary_pose)
        else:
            neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
            primary_full_body_pose = (neutral_head_pose, (0.0, 0.0), 0.0)
            self.state.last_primary_pose = clone_full_body_pose(primary_full_body_pose)

        return primary_full_body_pose

    def _update_primary_motion(self, current_time: float) -> None:
        """Advance queue state and idle behaviours for this tick."""
        self._manage_move_queue(current_time)
        self._manage_breathing(current_time)

    def _apply_head_tracking(self, pose: FullBodyPose, now: float) -> FullBodyPose:
        self._applied_camera_aim = None
        move = self.state.current_move
        if move is not None and not isinstance(move, BreathingMove):
            self._tracking_active = False
            self._base_assisting = False
            self._tracking_tick = None
            self._tracking_resume_after = now
            self._awaiting_post_gesture_aim = True
            self._gaze_mode = "holding"
            self._search_targets.clear()
            transition = self._gesture_transition
            if transition is not None and transition[0] is move:
                fraction = min(1.0, max(0.0, (now - transition[1]) / 0.5))
                blend = fraction**3 * (10.0 - 15.0 * fraction + 6.0 * fraction**2)
                start_head, start_antennas, start_yaw = transition[2]
                head, antennas, yaw = pose
                if fraction >= 1.0:
                    self._gesture_transition = None
                return (
                    linear_pose_interpolation(start_head, head, blend),
                    (
                        start_antennas[0] + blend * (antennas[0] - start_antennas[0]),
                        start_antennas[1] + blend * (antennas[1] - start_antennas[1]),
                    ),
                    start_yaw + blend * (yaw - start_yaw),
                )
            return pose
        self._gesture_transition = None
        if not self._head_tracking:
            return pose
        head = self._last_commanded_pose[0].copy()
        if not self._tracking_active:
            self._tracking_yaw.reset(math.atan2(float(head[1, 0]), float(head[0, 0])))
            self._tracking_pitch.reset(
                math.atan2(-float(head[2, 0]), math.hypot(float(head[0, 0]), float(head[1, 0])))
            )
            self._tracking_roll.reset(math.atan2(float(head[2, 1]), float(head[2, 2])))
            self._tracking_body.reset(self._last_commanded_pose[2])
            self._tracking_applied_person = None
            self._base_assisting = False
            self._tracking_active = True
        dt = 0.0 if self._tracking_tick is None else now - self._tracking_tick
        self._tracking_tick = now
        with self._status_lock:
            observation = self._tracking_observation
            group_glance = self._group_glance
            voice_deadline = self._voice_orient_deadline
            voice_pid = self._voice_orient_person_id
            camera_at = self._offscreen_camera_at
            measured_yaw = self._offscreen_measured_yaw
        voice_hold = observation is not None and observation[0] == voice_pid and now < voice_deadline
        if (
            observation is not None
            and observation[0] == voice_pid
            and self._voice_orient_turn_active
            and (
                now >= voice_deadline
                or (measured_yaw is not None and now - camera_at > self._offscreen_camera_gap_limit())
            )
        ):
            # A turn can expire but cannot be rearmed by a later camera frame.
            with self._status_lock:
                if self._tracking_observation is observation:
                    if measured_yaw is not None:
                        feedback_yaw = measured_yaw()
                        if now - self._offscreen_camera_at > self._offscreen_camera_gap_limit():
                            self._gaze_rejection = "stale_camera_during_voice_turn"
                        elif feedback_yaw is None:
                            self._gaze_rejection = "stale_head_feedback"
                        elif abs(math.remainder(observation[1] - feedback_yaw, math.tau)) > math.radians(2):
                            self._gaze_rejection = "offscreen_target_not_reached"
                    self._clear_voice_orient_locked()
            observation = self._tracking_observation
            voice_hold = False
        fresh = (
            observation is not None
            and (group_glance is None or now < group_glance.expires)
            and self._tracking_resume_after <= observation[3] <= now
            and (
                now - observation[3] <= self.tracking_settings.stale_after
                or (
                    voice_hold
                    and measured_yaw is not None
                    and 0 <= now - camera_at <= self.tracking_settings.stale_after
                )
                or (voice_hold and measured_yaw is not None and self._audio_orient_active())
                or (voice_hold and measured_yaw is None and not self._exclusive_group_gaze)
            )
        )
        if (
            (self._operator_mode == "face" and not fresh)
            or (self._exclusive_group_gaze and (not fresh or (voice_hold and not self._operator_offscreen)))
            or (self._awaiting_post_gesture_aim and not fresh)
        ):
            self._tracking_active = self._base_assisting = False
            self._tracking_tick = None
            self._gaze_mode = "holding"
            head, _, body_yaw = self._last_commanded_pose
            self._tracking_body.reset(body_yaw)
            return head.copy(), pose[1], body_yaw
        if fresh:
            self._awaiting_post_gesture_aim = False
        if self._gaze_mode == "settling" and now >= self._settle_until:
            # Skip left/right search sweeps — they thrash when faces flicker.
            self._gaze_mode = "holding"
            self._search_targets.clear()
        if fresh and self._gaze_mode != "settling":
            self._gaze_mode = "tracking"
            self._search_targets.clear()
        elif not fresh and self._gaze_mode == "tracking":
            self._gaze_mode = "holding"

        yaw_target = pitch_target = None
        if self._gaze_mode == "searching":
            if now - self._search_started > self.tracking_settings.search_timeout:
                self._search_targets.clear()
            if self._search_targets:
                target = self._search_targets[0]
                body = self._tracking_body.step(target, dt)
                if abs(body - target) < 0.02 and abs(self._tracking_body.velocity) < 0.03:
                    self._search_targets.popleft()
            else:
                body = self._tracking_body.step(None, dt)
                if abs(self._tracking_body.velocity) < 1e-6:
                    self._gaze_mode = "holding"
            yaw = self._search_neck_yaw + body
            # Search with an upright head — do not freeze a previous look-up/down tilt.
            pitch = self._tracking_pitch.step(0.0, dt)
            self._tracking_yaw.reset(yaw, self._tracking_body.velocity)
        else:
            if fresh and observation is not None and self._gaze_mode == "tracking":
                person, yaw_target, pitch_target, _timestamp = observation
                if not voice_hold or measured_yaw is not None or self._exclusive_group_gaze:
                    self._applied_camera_aim = observation
                if person != self._tracking_applied_person:
                    self._tracking_yaw.clear_error()
                    self._tracking_pitch.clear_error()
                    self._tracking_applied_person = person
            elif self._gaze_mode == "holding":
                # No fresh face: ease back to centered upright instead of freezing tilted.
                yaw_target = self._tracking_body.position
                pitch_target = 0.0
            # A coordinated voice turn drives the existing body axis to its planned target; the head rides on
            # the body at its ARM angle to it.
            orient_body = self._orient_body_target if self._coordinated_body and voice_hold else None
            yaw = self._tracking_yaw.step(yaw_target, dt)
            pitch = self._tracking_pitch.step(pitch_target, dt)
            # Head yaw is world-relative: rotating the base beneath it relieves
            # neck twist without rotating the camera away from the face.
            neck_yaw = yaw - self._tracking_body.position
            if orient_body is not None and yaw_target is not None:
                self._base_assisting = True
            elif (
                not fresh
                or yaw_target is None
                or group_glance is not None
                or (voice_hold and (measured_yaw is not None or self._exclusive_group_gaze))
            ):
                self._base_assisting = False
            elif abs(neck_yaw) >= (_NECK_ASSIST_ON_RAD if self._coordinated_body else math.radians(20)):
                self._base_assisting = True
            elif abs(neck_yaw) <= (_NECK_ASSIST_OFF_RAD if self._coordinated_body else math.radians(8)):
                self._base_assisting = False
            if orient_body is not None and yaw_target is not None:
                previous_body = self._tracking_body.position
                body = self._tracking_body.step(orient_body, dt)
                # Face tracking is closed-loop through the camera; a voice turn is closed-loop through measured
                # SDK feedback instead: the body axis advances only as far as the body has actually followed.
                sample = self._fresh_motion_feedback(now)
                if sample is None or sample.body_yaw is None:
                    body = previous_body  # No measured body: do not advance blind.
                    self._tracking_body.reset(body)
                else:
                    led_body = min(sample.body_yaw + _ORIENT_LEAD_RAD, max(sample.body_yaw - _ORIENT_LEAD_RAD, body))
                    if led_body != body:
                        body = led_body
                        # Carry the rate the robot actually allowed, so the axis neither stalls nor winds up.
                        self._tracking_body.reset(body, (body - previous_body) / dt if dt > 0 else 0.0)
                rigid = body + self._orient_neck  # Body phase: head held on the body (no neck motion).
                goal = self._orient_yaw_target
                if (
                    not self._orient_head_phase
                    and goal is not None
                    and sample is not None
                    and sample.body_yaw is not None
                    and abs(body - orient_body) <= _SETTLED_ERROR_RAD
                    and abs(sample.body_yaw - orient_body) <= _SETTLED_ERROR_RAD
                    and abs(goal - rigid) > _SETTLED_ERROR_RAD
                ):
                    # The body is at its target (e.g. its limit): the head continues on the body.
                    self._orient_head_phase = True
                if goal is not None:
                    # Natural gaze shift: the neck leads toward the voice (up to 25° ahead of its ARM angle on
                    # the body) while the body follows; once the gaze arrives the head holds it and the body
                    # catches up, re-centring the neck. After the body limit the head continues on the body.
                    # Same head controller and smoothing as face tracking, with the voice gaze as its target,
                    # paced by measured head feedback with a lead that clears the head's response threshold.
                    previous_yaw = self._tracking_yaw.position
                    yaw = self._tracking_yaw.step(goal, dt)
                    if sample is None:
                        yaw = previous_yaw  # No measured head: do not advance blind.
                        self._tracking_yaw.reset(yaw, 0.0)
                    else:
                        led = min(sample.yaw + _ORIENT_HEAD_LEAD_RAD, max(sample.yaw - _ORIENT_HEAD_LEAD_RAD, yaw))
                        if not self._orient_head_phase:
                            led = min(rigid + _ORIENT_NECK_LEAD_RAD, max(rigid - _ORIENT_NECK_LEAD_RAD, led))
                        if led != yaw:
                            yaw = led
                            self._tracking_yaw.reset(yaw, (yaw - previous_yaw) / dt if dt > 0 else 0.0)
                else:
                    yaw = rigid
                    self._tracking_yaw.reset(yaw, self._tracking_body.velocity)
            else:
                body = self._tracking_body.step(yaw if self._base_assisting else None, dt)
            if self._coordinated_body:
                # The existing head yaw limit applies relative to the body, not the room.
                neck_limit = min(self.tracking_settings.yaw_limit, HEAD_BODY_YAW_LIMIT_RAD)
                bounded_yaw = min(body + neck_limit, max(body - neck_limit, yaw))
                if bounded_yaw != yaw:
                    yaw = bounded_yaw
                    self._tracking_yaw.reset(yaw, self._tracking_body.velocity)
        roll = self._tracking_roll.step(0.0, dt)
        head[:3, :3] = create_head_pose(roll=roll, pitch=pitch, yaw=yaw, degrees=False)[:3, :3]
        result = (head, pose[1], body)
        self.state.last_primary_pose = clone_full_body_pose(result)
        return result

    def _calculate_blended_antennas(self, target_antennas: Tuple[float, float]) -> Tuple[float, float]:
        """Blend target antennas with listening freeze state and update blending."""
        now = self._now()
        listening = self._is_listening
        listening_antennas = self._listening_antennas
        blend = self._antenna_unfreeze_blend
        blend_duration = self._antenna_blend_duration
        last_update = self._last_listening_blend_time
        self._last_listening_blend_time = now

        if listening:
            antennas_cmd = listening_antennas
            new_blend = 0.0
        else:
            dt = max(0.0, now - last_update)
            if blend_duration <= 0:
                new_blend = 1.0
            else:
                new_blend = min(1.0, blend + dt / blend_duration)
            antennas_cmd = (
                listening_antennas[0] * (1.0 - new_blend) + target_antennas[0] * new_blend,
                listening_antennas[1] * (1.0 - new_blend) + target_antennas[1] * new_blend,
            )

        if listening:
            self._antenna_unfreeze_blend = 0.0
        else:
            self._antenna_unfreeze_blend = new_blend
            if new_blend >= 1.0:
                self._listening_antennas = (
                    float(target_antennas[0]),
                    float(target_antennas[1]),
                )

        return antennas_cmd

    def _offscreen_feedback_rejection(self, now: float) -> str | None:
        """Stop a committed turn if its measured yaw persistently trails submitted yaw."""
        feedback = self._offscreen_measured_yaw
        if feedback is None:
            return None
        measured = feedback()
        if measured is None or not math.isfinite(measured):
            return "stale_head_feedback"
        if self._tracking_observation is not None:
            goal_error = abs(math.remainder(self._tracking_observation[1] - measured, math.tau))
            if goal_error > _SETTLED_ERROR_RAD:
                self._voice_settled_since = None
            elif self._voice_settled_since is None:
                self._voice_settled_since = now
        previous = self._last_commanded_pose[0]
        submitted = math.atan2(float(previous[1, 0]), float(previous[0, 0]))
        error = abs(math.remainder(submitted - measured, math.tau))
        if self._orient_head_phase or (self._coordinated_body and self._orient_body_target is not None):
            # Head paced to 5° ahead of the measured head (also while the neck leads a coordinated turn);
            # the 6° instant bound still applies.
            self._offscreen_error_since, unsafe = None, error > _ORIENT_ERROR_STOP_RAD
        else:
            self._offscreen_error_since, unsafe = _tracking_error_gate(error, now, self._offscreen_error_since)
        return "offscreen_tracking_error" if unsafe else None

    def _finish_head_smoke_test(self, result: str) -> FullBodyPose:
        self._head_smoke_test = None
        self._head_smoke_result = result
        self.state.last_primary_pose = clone_full_body_pose(self._last_commanded_pose)
        logger.info("Head smoke test ended: %s", result)
        return self._last_commanded_pose

    def _head_smoke_target(self, test: _HeadSmokeTest, now: float) -> FullBodyPose:
        if self._head_smoke_stop.is_set():
            return self._finish_head_smoke_test("stop_motion")
        if self._control_write_failed or self._motor_gate != "enabled":
            return self._finish_head_smoke_test("control_unavailable")
        if not self._robot_side_hold_ready:
            return self._finish_head_smoke_test("robot_side_hold_unavailable")
        feedback = test.read_pose(now)
        if feedback is None or feedback.feedback_epoch != test.pose_epoch:
            return self._finish_head_smoke_test("stale_head_feedback")
        if not test.camera_fresh(now):
            return self._finish_head_smoke_test("stale_sdk_camera")
        start_head, antennas, body_yaw = test.start
        measured_yaw = feedback.yaw
        lower, upper = sorted((test.start_yaw, test.target_yaw))
        if not lower - _SETTLED_ERROR_RAD <= measured_yaw <= upper + _SETTLED_ERROR_RAD:
            return self._finish_head_smoke_test("unexpected_head_yaw")
        joints, _ = self.current_robot.get_current_joint_positions()
        if len(joints) != 7 or not np.isfinite(joints).all():
            return self._finish_head_smoke_test("invalid_joint_feedback")
        if abs(math.remainder(float(joints[0]) - body_yaw, math.tau)) > _SETTLED_ERROR_RAD:
            return self._finish_head_smoke_test("unexpected_body_yaw")
        offset = math.remainder(measured_yaw - test.start_yaw, math.tau)
        c, s = math.cos(offset), math.sin(offset)
        yaw_only = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ start_head[:3, :3]
        if np.trace(yaw_only.T @ feedback.matrix[:3, :3]) < 1 + 2 * math.cos(_SETTLED_ERROR_RAD):
            return self._finish_head_smoke_test("unexpected_head_tilt")

        last_head = self._last_commanded_pose[0]
        submitted_yaw = math.atan2(float(last_head[1, 0]), float(last_head[0, 0]))
        error = abs(math.remainder(submitted_yaw - measured_yaw, math.tau))
        test.error_since, unsafe = _tracking_error_gate(error, now, test.error_since)
        if unsafe:
            return self._finish_head_smoke_test("tracking_error")

        elapsed = now - test.started_at
        if elapsed >= _HEAD_TEST_DURATION_S:
            settled = (
                abs(math.remainder(test.target_yaw - measured_yaw, math.tau)) <= _SETTLED_ERROR_RAD
                and abs(math.remainder(test.target_yaw - submitted_yaw, math.tau)) < 1e-5
            )
            if not settled:
                test.settled_since = None
            elif test.settled_since is None:
                test.settled_since = now
            elif now - test.settled_since >= _SETTLED_HOLD_S:
                return self._finish_head_smoke_test("settled_candidate")
            if elapsed >= _HEAD_TEST_DURATION_S + _HEAD_TEST_SETTLE_TIMEOUT_S:
                return self._finish_head_smoke_test("settle_timeout")
        # A delayed tick must not jump ahead in the physical trajectory.
        test.progress = min(
            1.0,
            elapsed / _HEAD_TEST_DURATION_S,
            test.progress + self.target_period / _HEAD_TEST_DURATION_S,
        )
        head = linear_pose_interpolation(start_head, test.target_head, test.progress)
        return np.asarray(head, dtype=np.float32), antennas, body_yaw

    def _issue_control_command(
        self, head: NDArray[np.float32], antennas: Tuple[float, float], body_yaw: float
    ) -> None:
        """Send the pose to the robot with throttled error logging."""
        if self._stationary or (self._supervised_head_test and self._head_smoke_test is None):
            return
        aim, self._applied_camera_aim = self._applied_camera_aim, None
        try:
            # Keep invalidation and submission ordered across the camera and movement threads.
            with self._status_lock:
                now = self._now()
                if (self._motion_feedback_epoch is not None or aim is not None) and (
                    self._operator_mode is not None and now - self._motor_gate_sample_at >= 0.25
                ):
                    self._read_motor_gate(now)
                if self._motion_fault is not None:
                    self._hold_after_motion_fault(now)
                    return
                if (
                    self.supervised_voice_trial
                    and self._voice_trial is None
                    and not (
                        # After a coordinated handoff only the face controller may write; STOP or a mode change ends it.
                        self._voice_trial_graduated
                        and self._head_tracking
                        and self._operator_mode in {"face", "social"}
                    )
                ):
                    return
                reason = self._motion_feedback_rejection(now)
                if reason == "stale_head_feedback" and self._rebaseline_pre_wake_feedback(now):
                    reason = None
                trial = self._voice_trial
                if reason == "stale_head_feedback" and trial is not None and trial.wake_at is not None:
                    sample = self._fresh_motion_feedback(now)
                    if sample is not None:
                        # The gap closed: adopt the new epoch. The envelope and the 6° error checks below
                        # verify the fresh measured pose before anything else is written.
                        gap_ms = (now - trial.gap_since) * 1000 if trial.gap_since is not None else 0.0
                        logger.info("Follow Voice feedback gap closed after %.0f ms; re-verifying pose", gap_ms)
                        if trial.gap_since is not None:
                            trial.deadline += now - trial.gap_since
                        trial.gap_since = None
                        self._motion_feedback_epoch = sample.feedback_epoch
                        reason = None
                    elif trial.gap_since is None or now - trial.gap_since <= _FEEDBACK_GAP_GRACE_S:
                        if trial.gap_since is None:
                            trial.gap_since = now
                            logger.info("Follow Voice feedback gap: holding the last target until feedback returns")
                        return
                    else:
                        self._finish_voice_trial("feedback_gap_timeout", now, request_hold=False)
                        return
                elif reason == "stale_head_feedback" and trial is None and self._voice_trial_graduated:
                    # Same ride-through while holding the caller's face after the handoff.
                    sample = self._fresh_motion_feedback(now)
                    gap_since = self._tracking_gap_since
                    if sample is not None:
                        logger.info("Face tracking feedback gap closed; re-verifying pose")
                        self._tracking_gap_since, self._tracking_gap_long = None, False
                        self._motion_feedback_epoch = sample.feedback_epoch
                        reason = None
                    else:
                        # Write nothing until feedback returns, however long the Wi-Fi gap: a gap is not a pose
                        # error (operator 2026-12-06), and a 4.8 s stall latched stale_head_feedback (live 15:00:37).
                        if gap_since is None:
                            self._tracking_gap_since = now
                            logger.info("Face tracking feedback gap: holding the last target until feedback returns")
                        elif now - gap_since > _FEEDBACK_GAP_GRACE_S and not self._tracking_gap_long:
                            self._tracking_gap_long = True
                            logger.info(
                                "Face tracking feedback gap over %.0f s; still holding, no motor writes",
                                _FEEDBACK_GAP_GRACE_S,
                            )
                        return
                if reason is not None:
                    if trial is not None and trial.wake_at is None:
                        if reason == "stale_head_feedback":
                            if now < trial.deadline:
                                # Nothing has been commanded (a pending wake included): write nothing until
                                # feedback returns; the ARM pose is then re-verified before any motion.
                                return
                            reason = "wake_timeout"
                        self._finish_voice_trial(reason, now)
                    else:
                        self._latch_motion_fault(reason, now)
                    return
                if self.supervised_voice_trial and self._voice_trial is not None:
                    bounded = self._voice_trial_pose(head, aim, now, body_yaw)
                    if bounded is None:
                        return
                    head, antennas, body_yaw = bounded
                recovering_control = self._control_write_failed
                if self._head_smoke_test is not None:
                    head, antennas, body_yaw = self._head_smoke_target(self._head_smoke_test, self._now())
                    aim = None
                elif recovering_control:
                    # Resume with a hold before accepting targets captured on the recovered link.
                    head, antennas, body_yaw = self._last_commanded_pose
                    aim = None
                if aim is not None:
                    offscreen = aim[0] == self._voice_orient_person_id and self._offscreen_measured_yaw is not None
                    observed_at = self._offscreen_camera_at if offscreen else aim[3]
                    feedback_error = (
                        self._offscreen_feedback_rejection(now)
                        if offscreen and self._tracking_observation is aim
                        else None
                    )
                    gap_trial = self._voice_trial
                    if (
                        feedback_error == "stale_head_feedback"
                        and gap_trial is not None
                        and gap_trial.wake_at is not None
                        and self._motion_feedback_rejection(now) is None
                    ):
                        # The turn's measured-yaw source is pinned to the wake-time feedback epoch and stays empty
                        # after a gap (live 13:04:42). Main feedback is verified fresh on the current epoch: measure
                        # the turn from it (as re-centring does); every error check below still applies.
                        self._offscreen_measured_yaw = self._measured_head_yaw
                        feedback_error = self._offscreen_feedback_rejection(now)
                    if (
                        feedback_error == "stale_head_feedback"
                        and gap_trial is not None
                        and gap_trial.wake_at is not None
                    ):
                        # The turn's own measured-yaw source can lag the feedback stream by a tick after a Wi-Fi
                        # gap: same ride-through as above (hold, no new write; quiet end after the grace).
                        if gap_trial.gap_since is None:
                            gap_trial.gap_since = now
                            logger.info(
                                "Follow Voice turn feedback gap: holding the last target until feedback returns"
                            )
                        elif now - gap_trial.gap_since > _FEEDBACK_GAP_GRACE_S:
                            self._finish_voice_trial("feedback_gap_timeout", now, request_hold=False)
                        return
                    if feedback_error is None and gap_trial is not None and gap_trial.gap_since is not None:
                        logger.info(
                            "Follow Voice turn feedback returned after %.0f ms", (now - gap_trial.gap_since) * 1000
                        )
                        gap_trial.deadline += now - gap_trial.gap_since
                        gap_trial.gap_since = None
                    if feedback_error is not None and self._motion_feedback_epoch is not None:
                        self._latch_motion_fault(feedback_error, now)
                        return
                    if (
                        feedback_error is not None
                        or self._tracking_observation is not aim
                        or (offscreen and now >= self._voice_orient_deadline)
                        or (
                            not (offscreen and self._audio_orient_active())
                            and not 0 <= now - observed_at <= self.tracking_settings.stale_after
                        )
                        or (self._group_glance is not None and now >= self._group_glance.expires)
                        or (self._operator_mode is not None and self._motor_gate != "enabled")
                    ):
                        if self._voice_trial is not None and getattr(self, "_reaimed_at", None) == now:
                            return
                        self._gaze_rejection = feedback_error or (
                            f"daemon_motors_{self._motor_gate}"
                            if self._operator_mode is not None and self._motor_gate != "enabled"
                            else "stale_or_invalidated_aim"
                        )
                        if self._voice_trial is not None:
                            self._finish_voice_trial(self._gaze_rejection, now)
                            return
                        if offscreen and self._tracking_observation is aim:
                            self._clear_voice_orient_locked()
                        head, _, body_yaw = self._last_commanded_pose
                        self._tracking_active = self._base_assisting = False
                        self._tracking_tick = None
                        self._tracking_body.reset(body_yaw)
                        aim = None
                    else:
                        self._gaze_rejection = None
                if self._head_smoke_test is not None and self._head_smoke_stop.is_set():
                    head, antennas, body_yaw = self._finish_head_smoke_test("stop_motion")
                trial = self._voice_trial
                if trial is not None and not trial.controller_configured:
                    self.current_robot.stop_head_tracking()
                    self.current_robot.disable_wobbling()
                    self.current_robot.set_automatic_body_yaw(False)
                    trial.controller_configured = True
                    now = self._now()
                    reason = self._motion_feedback_rejection(now)
                    # Coordinated turns are regulated by motor feedback, not frames (see _audio_orient_active).
                    camera_ok = self._coordinated_body or trial.camera_fresh(now)
                    if reason is not None or not camera_ok or now >= trial.deadline:
                        self._finish_voice_trial(reason or "trial_expired_or_camera_stale_before_write", now)
                        return
                if self._awaiting_first_operator_aim:
                    if aim is None or self._operator_mode not in {"face", "voice", "social"}:
                        return
                    self._awaiting_first_operator_aim = False
                self.current_robot.set_target(head=head, antennas=antennas, body_yaw=body_yaw)
                self._last_commanded_pose = clone_full_body_pose((head, antennas, body_yaw))
                self._last_gaze_command = (aim[0], aim[3], now) if aim is not None else None
                if trial is not None and now - trial.last_log_at >= 0.1:
                    measured = self._fresh_motion_feedback(self._now())
                    logger.info(
                        "Supervised Follow Voice yaw submitted=%.2f° measured=%s body submitted=%.2f° measured=%s face=%s",
                        math.degrees(math.atan2(float(head[1, 0]), float(head[0, 0]))),
                        round(math.degrees(measured.yaw), 2) if measured is not None else None,
                        math.degrees(body_yaw),
                        round(math.degrees(measured.body_yaw), 2)
                        if measured is not None and measured.body_yaw is not None
                        else None,
                        trial.face_id,
                    )

                    def _tilt(m: NDArray[Any]) -> str:
                        pitch = math.degrees(math.asin(max(-1.0, min(1.0, -float(m[2, 0])))))
                        roll = math.degrees(math.atan2(float(m[2, 1]), float(m[2, 2])))
                        return f"pitch={pitch:.1f}° roll={roll:.1f}° z={float(m[2, 3]) * 1000:.1f}mm"

                    logger.info(
                        "Supervised Follow Voice tilt submitted %s measured %s",
                        _tilt(head),
                        _tilt(measured.matrix) if measured is not None else None,
                    )
                    trial.last_log_at = now
                if recovering_control:
                    self._tracking_resume_after = self._now()
                    self._sdk_control_recovered_at = self._tracking_resume_after
                    self._tracking_active = self._base_assisting = False
                    self._tracking_tick = None
                    self._control_write_failed = False
                    if self._gaze_rejection == "sdk_set_target_failed":
                        self._gaze_rejection = None
                    logger.info("SDK control writes resumed; waiting for fresh gaze observations")
        except Exception as e:
            self.clear_tracking_aim()
            with self._status_lock:
                if self._head_smoke_test is not None:
                    self._finish_head_smoke_test("control_or_feedback_error")
                self._last_gaze_command = None
                self._control_write_failed = True
                self._gaze_rejection = "sdk_set_target_failed"
                if self._motion_feedback_epoch is not None:
                    now = self._now()
                    if self._voice_trial is not None and self._voice_trial.wake_at is None:
                        self._finish_voice_trial("sdk_set_target_failed", now)
                    else:
                        self._latch_motion_fault("sdk_set_target_failed", now)
            self._tracking_active = False
            self._base_assisting = False
            self._tracking_tick = None
            now = self._now()
            if now - self._last_set_target_err >= self._set_target_err_interval:
                msg = f"Failed to set robot target: {e}"
                if self._set_target_err_suppressed:
                    msg += f" (suppressed {self._set_target_err_suppressed} repeats)"
                    self._set_target_err_suppressed = 0
                logger.error(msg)
                self._last_set_target_err = now
            else:
                self._set_target_err_suppressed += 1

    def _voice_trial_pose(
        self,
        head: NDArray[np.float32],
        aim: tuple[int, float, float, float] | None,
        now: float,
        body_cmd: float | None = None,
    ) -> FullBodyPose | None:
        """Enforce the trial envelope at the final audio and visual write boundary.

        Without coordinated body motion the body stays at its ARM yaw. With it, the body may move only
        between its ARM yaw and the planned body target, and the head stays within the existing head yaw
        limit relative to the measured body.
        """
        trial = self._voice_trial
        assert trial is not None
        # An audio-oriented coordinated turn does not depend on frames: motor feedback (below) is its
        # safety signal. Elsewhere (before a wake, uncoordinated, synthetic orient) frames still gate.
        camera_ok = self._audio_orient_active() or trial.camera_fresh(now)
        if not camera_ok:
            if trial.wake_at is None and now < trial.deadline:
                return None  # Before a wake nothing has been commanded; write nothing until frames return.
            self._finish_voice_trial("stale_sdk_camera", now)
            return None
        if now >= trial.deadline:
            result = (
                "wake_timeout"
                if trial.wake_at is None
                else (
                    "handoff_did_not_settle"
                    if trial.face_id is not None
                    else "orient_did_not_settle"
                    if trial.orient_test
                    else "recenter_did_not_settle"
                    if trial.recenter
                    else "no_face_within_trial_envelope"
                )
            )
            if (
                result == "no_face_within_trial_envelope"
                and self._coordinated_body
                and not trial.mirror_tried
                and trial.heard_yaw is not None
                and self._mirror_turn_locked(trial, now)
            ):
                return None  # Nobody at the heard bearing: now searching its front/back mirror behind.
            # A completed search that found no one is not a motion fault when the robot is verifiably holding
            # its last command on fresh feedback. Continuous mode then re-centres and listens again.
            benign = False
            if result == "no_face_within_trial_envelope" and self._continuous:
                held = self._fresh_motion_feedback(now)
                last = self._last_commanded_pose
                benign = (
                    held is not None
                    and held.body_yaw is not None
                    and held.feedback_epoch == self._motion_feedback_epoch
                    and abs(held.yaw - math.atan2(float(last[0][1, 0]), float(last[0][0, 0]))) <= _ORIENT_HEAD_LEAD_RAD
                    and abs(held.body_yaw - last[2]) <= math.radians(3)
                )
            self._finish_voice_trial(result, now, request_hold=not benign)
            return None
        sample = self._fresh_motion_feedback(now)
        if sample is None or sample.feedback_epoch != self._motion_feedback_epoch:
            self._finish_voice_trial("stale_head_feedback", now)
            return None
        start, antennas, body = trial.start
        assert self._voice_trial_yaw_bounds is not None and self._voice_trial_body_bounds is not None
        lower, upper = self._voice_trial_yaw_bounds
        body_lower, body_upper = self._voice_trial_body_bounds
        neck_limit = min(self.tracking_settings.yaw_limit, HEAD_BODY_YAW_LIMIT_RAD)
        delta = math.remainder(sample.yaw - trial.start_yaw, math.tau)
        c, s = math.cos(delta), math.sin(delta)
        expected = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ start[:3, :3]
        if (
            sample.body_yaw is None
            or not body_lower - _SETTLED_ERROR_RAD <= sample.body_yaw <= body_upper + _SETTLED_ERROR_RAD
            or (
                trial.wake_at is None
                and abs(math.remainder(sample.body_yaw - body, math.tau)) > _LISTEN_POSE_TOLERANCE_RAD
            )
            or abs(sample.yaw - sample.body_yaw) > neck_limit + _SETTLED_ERROR_RAD
            or sample.antennas is None
            or (
                not _antennas_match(trial, sample.antennas, now)
                if trial.antenna_history
                else any(
                    abs(measured - start_angle) > _SETTLED_ERROR_RAD
                    for measured, start_angle in zip(sample.antennas, antennas, strict=True)
                )
            )
            or not lower - _SETTLED_ERROR_RAD <= sample.yaw <= upper + _SETTLED_ERROR_RAD
            or (trial.wake_at is None and abs(delta) > _LISTEN_POSE_TOLERANCE_RAD)
            or (
                np.trace(expected.T @ sample.matrix[:3, :3]) < 1 + 2 * math.cos(_SETTLED_ERROR_RAD)
                if not trial.posture_history
                else not _tilt_matches(
                    trial,
                    sample.matrix,
                    now,
                    _HEAD_COCK_TILT_TOLERANCE_RAD if trial.cock_used or trial.recenter else _SETTLED_ERROR_RAD,
                )
            )
        ):
            self._finish_voice_trial("unexpected_trial_pose", now)
            return None
        if trial.wake_at is None or aim is None or not camera_ok:
            trial.progress_pose = None  # Paused (no new command): restart the progress check on resume.
            return None
        if aim[0] != (trial.face_id if trial.face_id is not None else self._voice_orient_person_id):
            return None
        previous = self._last_commanded_pose[0]
        submitted = math.atan2(float(previous[1, 0]), float(previous[0, 0]))
        submitted_body = self._last_commanded_pose[2]
        head_error, body_error = abs(sample.yaw - submitted), abs(sample.body_yaw - submitted_body)
        if self._orient_head_phase or self._coordinated_body:
            # Head paced to at most 5° ahead of the measured head (face-tracking style): the 6° instant gate
            # bounds lag; the stall check below catches a head that stops following.
            trial.error_since, unsafe = None, head_error > _ORIENT_ERROR_STOP_RAD
        else:
            trial.error_since, unsafe = _tracking_error_gate(head_error, now, trial.error_since)
        if unsafe:
            self._finish_voice_trial("offscreen_tracking_error", now)
            return None
        if self._coordinated_body:
            # The body leads its measured position by at most 5°; 6° of error stops the turn at once.
            trial.body_error_since, unsafe = None, body_error > _ORIENT_ERROR_STOP_RAD
        else:
            trial.body_error_since, unsafe = _tracking_error_gate(body_error, now, trial.body_error_since)
        if (
            not unsafe
            and trial.body_target is not None
            and trial.target_yaw is not None
            and self._orient_body_target is not None
        ):
            # Feedback-regulated turn: while the command waits on the robot, the robot must keep moving.
            pose = (sample.yaw, sample.body_yaw)
            if (
                trial.progress_pose is None
                or trial.progress_at is None
                or max(
                    abs(pose[0] - trial.progress_pose[0]),
                    abs(pose[1] - trial.progress_pose[1]),
                )
                >= _ORIENT_PROGRESS_RAD
            ):
                trial.progress_pose, trial.progress_at = pose, now
            if self._orient_head_phase:
                lead = _ORIENT_HEAD_LEAD_RAD
                waiting = head_error >= lead - _ORIENT_PROGRESS_RAD
                remaining = abs(trial.target_yaw - sample.yaw)
            else:
                lead = _ORIENT_LEAD_RAD
                waiting = max(head_error, body_error) >= lead - _ORIENT_PROGRESS_RAD
                remaining = abs(trial.body_target - sample.body_yaw)
            if waiting and remaining > lead and now - trial.progress_at > _ORIENT_STALL_S:
                self._finish_voice_trial("orient_not_following", now)
                return None
        if unsafe:
            self._finish_voice_trial("body_tracking_error", now)
            return None
        yaw = max(lower, min(upper, math.atan2(float(head[1, 0]), float(head[0, 0]))))
        body_c = body
        if trial.body_target is not None and body_cmd is not None:
            body_c = max(body_lower, min(body_upper, float(body_cmd)))
            yaw = max(body_c - neck_limit, min(body_c + neck_limit, yaw))
        if (trial.orient_test or trial.recenter) and trial.target_yaw is not None:
            # Coordinated-motion validation / re-centring: settle on the planned gaze and body, then disarm
            # without a fault. A head-on-body phase settles within the head's ~3° response threshold.
            body_goal = body if trial.body_target is None else trial.body_target
            head_tol = 2 * _SETTLED_ERROR_RAD if self._orient_head_phase else _SETTLED_ERROR_RAD
            if (
                abs(sample.yaw - trial.target_yaw) <= head_tol
                and abs(submitted - trial.target_yaw) <= _SETTLED_ERROR_RAD
                and abs(sample.body_yaw - body_goal) <= _SETTLED_ERROR_RAD
            ):
                trial.settled_since = now if trial.settled_since is None else trial.settled_since
                if now - trial.settled_since >= _SETTLED_HOLD_S:
                    self._finish_voice_trial(
                        "recentered" if trial.recenter else "orient_settled", now, request_hold=False
                    )
                    return None
            else:
                trial.settled_since = None
        if (
            trial.face_id is not None
            and trial.side * (sample.yaw - trial.start_yaw) > 0
            # The known 2–3° head servo residual is tracking quality; the error gate above still bounds lag.
            and abs(sample.yaw - aim[1]) <= (2 * _SETTLED_ERROR_RAD if self._coordinated_body else _SETTLED_ERROR_RAD)
            and abs(submitted - aim[1]) <= _SETTLED_ERROR_RAD
        ):
            trial.settled_since = now if trial.settled_since is None else trial.settled_since
            if now - trial.settled_since >= _SETTLED_HOLD_S:
                if self._coordinated_body:
                    self._graduate_voice_trial_locked(now)
                else:
                    self._finish_voice_trial("face_handoff_settled", now, request_hold=False)
                return None
        elif not (trial.orient_test or trial.recenter):
            trial.settled_since = None
        if self._coordinated_body and not trial.orient_test:
            yaw = self._look_around_yaw(trial, sample, yaw, submitted, now, lower, upper, body_c, neck_limit)
        if self._coordinated_body and not trial.orient_test and _curious_posture_enabled():
            bounded = self._natural_posture(trial, start, yaw, now)
        else:
            # The head keeps its ARM tilt and height: on the robot pitch/roll follow small changes only after a
            # ~3° deadband, so a slewed posture cannot stay within the 2° tilt check (2026-12-05 18:29, 18:31).
            c, s = math.cos(yaw - trial.start_yaw), math.sin(yaw - trial.start_yaw)
            bounded = start.copy()
            bounded[:3, :3] = np.array(((c, -s, 0), (s, c, 0), (0, 0, 1))) @ start[:3, :3]
            if self._coordinated_body and not trial.orient_test and trial.wake_at is not None:
                bounded[:3, :3] = bounded[:3, :3] @ self._head_cock_rotation(trial, start, now)
        if body_c != body:
            # The head platform sits on the body: carry its position with the body rotation.
            cb, sb = math.cos(body_c - body), math.sin(body_c - body)
            bounded[:2, 3] = np.array(((cb, -sb), (sb, cb))) @ start[:2, 3]
        if (
            self._coordinated_body
            and not trial.orient_test
            and trial.wake_at is not None
            and _curious_posture_enabled()
        ):
            # Off by default: on the robot a moving head position couples into a lagging tilt and trips the
            # 2° tilt check (2026-12-05 18:45). Position is not part of that check; the rotation is unchanged.
            fraction = min(1.0, max(0.0, (now - trial.wake_at) / _POSTURE_LIFT_S))
            centre = 1.0 - fraction * fraction * (3.0 - 2.0 * fraction)
            bounded[:2, 3] = bounded[:2, 3] * centre
            z0 = float(start[2, 3])
            bounded[2, 3] = max(z0, 0.0) + (z0 - max(z0, 0.0)) * centre
        if self._coordinated_body and not trial.orient_test and trial.wake_at is not None:
            return bounded, self._curious_antennas(trial, antennas, now), body_c
        return bounded, antennas, body_c

    def _head_cock_rotation(self, trial: _VoiceTrial, start: NDArray[np.float32], now: float) -> NDArray[np.float64]:
        """Head-frame roll for a curious head cock toward the voice; a re-centre levels a cocked head.

        Roll only (pitch and height keep their ARM values), slewed at a bounded rate. Each command's tilt row
        is remembered so the envelope compares the measured tilt with recent commands.
        """
        start_roll = math.atan2(float(start[2, 1]), float(start[2, 2]))
        if trial.recenter:
            target = -start_roll if abs(start_roll) > _HEAD_COCK_LEVEL_RAD else 0.0
        else:
            target = trial.side * _HEAD_COCK_ROLL_RAD  # Held through a face handoff; face tracking unwinds it.
        dt = 0.0 if trial.cock_at is None else max(0.0, min(0.1, now - trial.cock_at))
        trial.cock_at = now
        limit = _HEAD_COCK_RATE_RAD_S * dt
        trial.cock += max(-limit, min(limit, target - trial.cock))
        if trial.recenter:
            # A held steep pitch sags under gravity during the turn back and tripped the 2° tilt check
            # (live 12:50:29: -28° commanded, -30.5° measured). Level it while re-centring.
            start_pitch = math.asin(max(-1.0, min(1.0, -float(start[2, 0]))))
            pitch_goal = -start_pitch if abs(start_pitch) > _HEAD_COCK_LEVEL_RAD else 0.0
            pitch_limit = _RECENTER_PITCH_RATE_RAD_S * dt
            trial.level_pitch += max(-pitch_limit, min(pitch_limit, pitch_goal - trial.level_pitch))
        trial.cock_used = trial.cock_used or abs(trial.cock) > 1e-6 or abs(trial.level_pitch) > 1e-6

        def _rx(angle: float) -> NDArray[np.float64]:
            c, s = math.cos(angle), math.sin(angle)
            return np.array(((1.0, 0.0, 0.0), (0.0, c, -s), (0.0, s, c)))

        cp, sp = math.cos(trial.level_pitch), math.sin(trial.level_pitch)
        pitch = np.array(((cp, 0.0, sp), (0.0, 1.0, 0.0), (-sp, 0.0, cp)))
        # start = Rz·Ry(p0)·Rx(r0): undo r0, change pitch, restore r0 plus the cock, so yaw and roll are kept.
        roll: NDArray[np.float64] = _rx(-start_roll) @ pitch @ _rx(start_roll) @ _rx(trial.cock)
        tilt = np.asarray(start[:3, :3], dtype=np.float64) @ roll
        # Face tracking continues from the cocked posture without a jump (see _graduate_voice_trial_locked).
        trial.posture = (
            math.asin(max(-1.0, min(1.0, -float(tilt[2, 0])))),
            math.atan2(float(tilt[2, 1]), float(tilt[2, 2])),
        )
        trial.posture_history.append((now, tilt[2].copy()))
        trial.posture_history[:] = [entry for entry in trial.posture_history if now - entry[0] <= _POSTURE_HISTORY_S]
        return roll

    def _curious_antennas(self, trial: _VoiceTrial, rest: tuple[float, float], now: float) -> tuple[float, float]:
        """Antenna curiosity display after a wake: a wiggle on hearing it, a sway while looking around.

        Antennas mirror each other (direction-agnostic) around their ARM angles and slew at a bounded rate;
        each command is remembered so the envelope compares measured antennas with recent commands.
        """
        assert trial.wake_at is not None
        elapsed = now - trial.wake_at
        if trial.recenter or trial.face_id is not None:
            offset = 0.0
        elif elapsed < _ANTENNA_WIGGLE_S:
            fade = 1.0 - elapsed / _ANTENNA_WIGGLE_S
            offset = _ANTENNA_WIGGLE_RAD * fade * math.sin(math.tau * _ANTENNA_WIGGLE_HZ * elapsed)
        elif trial.scan_started is not None:
            offset = _ANTENNA_SWAY_RAD * math.sin(math.tau * _ANTENNA_SWAY_HZ * (now - trial.scan_started))
        else:
            offset = 0.0
        # Ear-perk: antennas are (right, left), each turning outward with its own sign; the voice-side one
        # turns further outward while searching.
        perk = 0.0 if trial.recenter or trial.face_id is not None else _ANTENNA_PERK_RAD
        target = (
            rest[0] + offset - (perk if trial.side < 0 else 0.0),
            rest[1] - offset + (perk if trial.side > 0 else 0.0),
        )
        current = trial.antenna_cmd or rest
        dt = 0.0 if trial.antenna_at is None else max(0.0, min(0.1, now - trial.antenna_at))
        trial.antenna_at = now
        limit = _ANTENNA_RATE_RAD_S * dt
        command = tuple(c + max(-limit, min(limit, t - c)) for c, t in zip(current, target, strict=True))
        trial.antenna_cmd = (float(command[0]), float(command[1]))
        trial.antenna_history.append((now, trial.antenna_cmd))
        trial.antenna_history[:] = [entry for entry in trial.antenna_history if now - entry[0] <= _POSTURE_HISTORY_S]
        return trial.antenna_cmd

    def _look_around_yaw(
        self,
        trial: _VoiceTrial,
        sample: MeasuredHeadPose,
        yaw: float,
        submitted: float,
        now: float,
        lower: float,
        upper: float,
        body_c: float,
        neck_limit: float,
    ) -> float:
        """At the sound bearing with no face yet, look a little to each side, paced by the measured head."""
        if trial.recenter or trial.face_id is not None or trial.target_yaw is None:
            return yaw
        if trial.scan_started is None:
            body_arrived = trial.body_target is None or (
                sample.body_yaw is not None and abs(sample.body_yaw - trial.body_target) <= _SETTLED_ERROR_RAD
            )
            if trial.progress_yaw is None or abs(sample.yaw - trial.progress_yaw) > math.radians(0.5):
                trial.progress_yaw, trial.progress_at = sample.yaw, now
            # Servo steady-state lag can park the head ~5° short of the bearing (live 13:12:31: 59° of 65°,
            # frozen 7 s). Stalled close to the bearing counts as arrived, so the search still happens.
            stalled = (
                trial.progress_at is not None
                and now - trial.progress_at >= _SCAN_STALL_S
                and abs(sample.yaw - trial.target_yaw) <= _SCAN_STALL_RAD
            )
            if not stalled and (not body_arrived or abs(sample.yaw - trial.target_yaw) > 2 * _SETTLED_ERROR_RAD):
                return yaw
            trial.scan_started = now
            logger.info("Supervised Follow Voice at the sound bearing without a face; looking around")
        offsets = (0.0, _SCAN_OFFSET_RAD, -_SCAN_OFFSET_RAD, 0.0)
        desired = trial.target_yaw + offsets[int((now - trial.scan_started) / _SCAN_DWELL_S) % len(offsets)]
        dt = 0.0 if trial.scan_at is None else max(0.0, min(0.1, now - trial.scan_at))
        trial.scan_at = now
        step = max(-_SCAN_RATE_RAD_S * dt, min(_SCAN_RATE_RAD_S * dt, desired - submitted))
        scan = max(sample.yaw - _SCAN_PACE_RAD, min(sample.yaw + _SCAN_PACE_RAD, submitted + step))
        scan = max(lower, min(upper, scan))
        return max(body_c - neck_limit, min(body_c + neck_limit, scan))

    def _mirror_turn_locked(self, trial: _VoiceTrial, now: float) -> bool:
        """Re-aim a woken turn at the front/back mirror of the heard bearing. Status lock held.

        The microphone array reports 0-180°, so a voice behind on the left reads as the matching angle in front
        on the left. The mirror keeps the side; the turn is re-planned from the ARM pose with every existing
        envelope, body-limit and feedback check, exactly like the first turn.
        """
        trial.mirror_tried = True
        assert trial.heard_yaw is not None
        relative = math.remainder(trial.heard_yaw - trial.start_yaw, math.tau)
        mirror_relative = math.copysign(math.pi, relative) - relative
        if abs(mirror_relative) - abs(relative) < math.radians(20):
            return False  # Near 90° the mirror is the same direction: nothing new to search.
        mirror = trial.start_yaw + mirror_relative
        # Aim no further than body plus neck can face (live 15:38: an unclamped 189° mirror drove the base into
        # its limit and faulted); the camera's half-FOV covers the rest of the way behind.
        reach = (
            _MIRROR_BODY_LIMIT_RAD + min(self.tracking_settings.yaw_limit, HEAD_BODY_YAW_LIMIT_RAD) - math.radians(5)
        )
        mirror = max(-reach, min(reach, mirror))  # Clamp unwrapped: 189° means "behind on the left", not -171°.
        if abs(mirror - trial.start_yaw) - abs(relative) < math.radians(20):
            return False  # The reachable mirror is no further than the first search.
        hold = self._coordinated_hold_s(trial, mirror)
        pitch = self._tracking_observation[2] if self._tracking_observation is not None else 0.0
        trial.scan_started = trial.scan_at = trial.progress_yaw = trial.progress_at = None
        logger.info(
            "Follow Voice found nobody at %.0f°; checking the mirror direction behind at %.0f°",
            math.degrees(trial.target_yaw or trial.heard_yaw),
            math.degrees(mirror),
        )
        self._reaimed_at = now  # This tick's captured aim is now superseded: hold one tick, not a rejection.
        if not self._commit_trial_turn_locked(trial, mirror, now, hold):
            return False
        self._install_voice_observation_locked(
            self._voice_orient_person_id,
            trial.target_yaw or mirror,
            pitch,
            now,
            hold,
            self._measured_head_yaw,
            now,
        )
        return True

    def _natural_posture(
        self, trial: _VoiceTrial, start: NDArray[np.float32], yaw: float, now: float
    ) -> NDArray[np.float32]:
        """Head pose for a woken turn: lifted upright, looking slightly up with a curious tilt.

        Pitch and roll slew at a bounded rate toward their targets and the head rises to the neutral height;
        each command's tilt is remembered so the envelope can compare the measured tilt with it.
        """
        if trial.posture is None:
            trial.posture = (
                math.asin(max(-1.0, min(1.0, -float(start[2, 0])))),
                math.atan2(float(start[2, 1]), float(start[2, 2])),
            )
        if trial.recenter:
            target = (0.0, 0.0)
        elif trial.scan_started is not None and trial.face_id is None:
            offset = math.remainder(yaw - (trial.target_yaw or yaw), math.tau)
            roll_side = trial.side if abs(offset) < math.radians(3) else (1 if offset > 0 else -1)
            target = (_SCAN_PITCH_RAD, roll_side * _CURIOUS_ROLL_RAD)
        else:
            target = (_CURIOUS_PITCH_RAD, trial.side * _CURIOUS_ROLL_RAD)
        dt = 0.0 if trial.posture_at is None else max(0.0, min(0.1, now - trial.posture_at))
        trial.posture_at = now
        limit = _POSTURE_RATE_RAD_S * dt
        pitch, roll = (
            current + max(-limit, min(limit, goal - current))
            for current, goal in zip(trial.posture, target, strict=True)
        )
        trial.posture = (pitch, roll)
        cy, sy, cp, sp, cr, sr = (
            math.cos(yaw),
            math.sin(yaw),
            math.cos(pitch),
            math.sin(pitch),
            math.cos(roll),
            math.sin(roll),
        )
        rotation = np.array(
            (
                (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
                (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
                (-sp, cp * sr, cp * cr),
            )
        )
        pose = start.copy()
        pose[:3, :3] = rotation
        started = trial.wake_at if trial.wake_at is not None else now
        fraction = min(1.0, max(0.0, (now - started) / _POSTURE_LIFT_S))
        lift = fraction * fraction * (3.0 - 2.0 * fraction)
        pose[2, 3] = float(start[2, 3]) + lift * (max(float(start[2, 3]), 0.0) - float(start[2, 3]))
        trial.posture_history.append((now, rotation[2].copy()))
        trial.posture_history[:] = [entry for entry in trial.posture_history if now - entry[0] <= _POSTURE_HISTORY_S]
        return pose

    def _update_frequency_stats(
        self,
        loop_start: float,
        prev_loop_start: float,
        stats: LoopFrequencyStats,
    ) -> LoopFrequencyStats:
        """Update frequency statistics based on the current loop start time."""
        period = loop_start - prev_loop_start
        if period > 0:
            stats.last_freq = 1.0 / period
            stats.count += 1
            delta = stats.last_freq - stats.mean
            stats.mean += delta / stats.count
            stats.m2 += delta * (stats.last_freq - stats.mean)
            stats.min_freq = min(stats.min_freq, stats.last_freq)
        return stats

    def _schedule_next_tick(self, loop_start: float, stats: LoopFrequencyStats) -> Tuple[float, LoopFrequencyStats]:
        """Compute sleep time to maintain target frequency and update potential freq."""
        computation_time = self._now() - loop_start
        stats.potential_freq = 1.0 / computation_time if computation_time > 0 else float("inf")
        sleep_time = max(0.0, self.target_period - computation_time)
        return sleep_time, stats

    def _record_frequency_snapshot(self, stats: LoopFrequencyStats) -> None:
        """Store a thread-safe snapshot of current frequency statistics."""
        with self._status_lock:
            self._freq_snapshot = LoopFrequencyStats(
                mean=stats.mean,
                m2=stats.m2,
                min_freq=stats.min_freq,
                count=stats.count,
                last_freq=stats.last_freq,
                potential_freq=stats.potential_freq,
            )

    def _maybe_log_frequency(self, loop_count: int, print_interval_loops: int, stats: LoopFrequencyStats) -> None:
        """Emit frequency telemetry when enough loops have elapsed."""
        if loop_count % print_interval_loops != 0 or stats.count == 0:
            return

        variance = stats.m2 / stats.count if stats.count > 0 else 0.0
        lowest = stats.min_freq if stats.min_freq != float("inf") else 0.0
        logger.debug(
            "Loop freq - avg: %.2fHz, variance: %.4f, min: %.2fHz, last: %.2fHz, potential: %.2fHz, target: %.1fHz",
            stats.mean,
            variance,
            lowest,
            stats.last_freq,
            stats.potential_freq,
            self.target_frequency,
        )
        if self._head_tracking:
            with self._status_lock:
                observation = self._tracking_observation
            age = self._now() - observation[3] if observation is not None else float("inf")
            logger.debug(
                "Tracking person=%s age=%.3fs yaw=%.3f pitch=%.3f velocity=(%.3f, %.3f) rad/s",
                self._tracking_applied_person,
                age,
                self._tracking_yaw.position,
                self._tracking_pitch.position,
                self._tracking_yaw.velocity,
                self._tracking_pitch.velocity,
            )
        stats.reset()

    def prepare_for_start(self) -> bool:
        """Reserve startup motion before the movement worker begins."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                raise RuntimeError("Startup motion requires a stopped movement worker")
            if self._stationary or (self.supervised_voice_trial and not self._startup_wake):
                logger.info("Stationary diagnostics enabled: startup and worker motion writes disabled")
                return False
            if self._no_startup_motion:
                logger.info("Startup motion disabled; waiting for an operator-selected gaze mode and a valid target")
                return False
            self.current_robot.stop_head_tracking()
            self.current_robot.disable_wobbling()
            if self.supervised_shadow:
                self.current_robot.set_automatic_body_yaw(False)
            if self._supervised_head_test:
                logger.info(
                    "Supervised head test startup requires existing holding torque and skips wake or settling motion"
                )
                return False
            woke = self._wake_up_if_sleeping()
            try:
                self.current_robot.enable_motors()
                logger.info("Motors enabled for live Reachy Mini camera / motion")
            except (RuntimeError, OSError) as exc:
                logger.warning("Could not enable motors at startup: %s", exc)
            return woke

    def sleep_robot(self) -> None:
        """Transfer movement ownership to the SDK sleep trajectory after joining the worker."""
        with self._lifecycle_lock:
            if (
                self._supervised_head_test
                or self._stationary
                or self.supervised_voice_trial
                or self._motion_fault is not None
                or self._awaiting_first_operator_aim
            ):
                raise RuntimeError("Sleep motion is unavailable during supervised diagnostics")
            self.stop(reset_to_neutral=False)
            self.current_robot.goto_sleep()

    def _wake_up_if_sleeping(self) -> bool:
        """Wake a sleeping robot, otherwise smoothly settle upright before tracking."""
        try:
            head_pose = np.asarray(self.current_robot.get_current_head_pose(), dtype=np.float64)
        except (AssertionError, RuntimeError, OSError, TypeError, ValueError) as exc:
            logger.warning("Could not read robot pose before startup wake-up check: %s", exc)
            return False
        if head_pose.shape != (4, 4) or not np.isfinite(head_pose).all():
            logger.warning("Startup motion skipped because the measured head pose is invalid")
            return False

        if not _is_sleep_head_pose(head_pose):
            logger.info("Settling into the upright startup pose before tracking.")
            self.current_robot.enable_motors()
            self.current_robot.goto_target(head=np.eye(4), body_yaw=0.0, duration=2.0)
            self._hold_upright_height()
            return False

        logger.info("Robot is in sleep pose; running wake-up movement.")
        try:
            self.current_robot.enable_motors()
            self.current_robot.wake_up()
        except Exception as e:
            logger.error("Failed to run wake-up movement: %s", e)
            return False
        self._hold_upright_height()
        return True

    def _hold_upright_height(self) -> None:
        """Hold the neutral height the (blocking) startup settle or wake-up just commanded.

        Without this the first ARM adopted the measured height, which sags under load, and the head never
        returned upright (live 2026-12-08: -4.4 mm six minutes after a settle to 0 mm, -18 mm by the end).
        The same sag tolerance applies: a head measured outside it keeps its measured height.
        """
        self._arm_height_baseline_m = self._arm_height_m = 0.0

    def start(self) -> None:
        """Start the worker thread that drives the 60 Hz control loop."""
        with self._lifecycle_lock:
            if self._thread is not None and self._thread.is_alive():
                logger.warning("Move worker already running; start() ignored")
                return
            head = np.asarray(self.current_robot.get_current_head_pose(), dtype=np.float32)
            joints, antennas = self.current_robot.get_current_joint_positions()
            if head.shape != (4, 4) or len(joints) != 7 or len(antennas) != 2:
                raise RuntimeError("Cannot start movement without a valid current robot pose")
            measured_z = float(head[2, 3])
            head = self._arm_start_head(head)
            if self._arm_height_baseline_m is not None:
                logger.info(
                    "Startup posture: commanded height %.1f mm, measured %.1f mm (upright neutral 0.0 mm)",
                    float(head[2, 3]) * 1000,
                    measured_z * 1000,
                )
            self.state.last_primary_pose = (head.copy(), (float(antennas[0]), float(antennas[1])), float(joints[0]))
            self._last_commanded_pose = clone_full_body_pose(self.state.last_primary_pose)
            self._awaiting_first_operator_aim = self._no_startup_motion
            self._stop_event.clear()
            self._thread = threading.Thread(target=self.working_loop, daemon=True)
            self._thread.start()
            logger.debug("Move worker started")

    def stop(self, reset_to_neutral: bool = True) -> None:
        """Request the worker thread to stop and wait for it to exit.

        Optionally resets the robot to a neutral position after stopping.
        """
        reset_to_neutral = reset_to_neutral and not (
            self._supervised_head_test
            or self._stationary
            or self.supervised_voice_trial
            or self._awaiting_first_operator_aim
        )
        with self._lifecycle_lock:
            if self._thread is None or not self._thread.is_alive():
                logger.debug("Move worker not running; stop() ignored")
                return

            if reset_to_neutral:
                logger.info("Stopping movement manager and resetting to neutral position...")
            else:
                logger.info("Stopping movement manager...")

            # Stop the worker thread first so it doesn't interfere
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join()
                self._thread = None
            logger.debug("Move worker stopped")

            # The worker may exit before polling its queue. Discard its pending
            # commands so an old gesture or smoke test cannot run on a new start.
            while True:
                try:
                    self._command_queue.get_nowait()
                except Empty:
                    break
            self._handle_command("clear_queue", None, self._now())

            if self._head_tracking and not self.supervised_voice_trial:
                try:
                    self.current_robot.stop_head_tracking()
                except Exception as e:
                    logger.warning("Failed to stop head tracking: %s", e)
            with self._status_lock:
                self._head_tracking = False
            self.clear_tracking_aim()
            self._tracking_active = False
            self._tracking_tick = None

            if self._stationary or self.supervised_voice_trial:
                return
            try:
                self.current_robot.disable_wobbling()
            except (RuntimeError, OSError) as exc:
                logger.warning("Could not disable wobbling at shutdown: %s", exc)

            if not reset_to_neutral or self._motion_fault is not None:
                return

            # Reset to neutral position using goto_target (same approach as wake_up)
            try:
                neutral_head_pose = create_head_pose(0, 0, 0, 0, 0, 0, degrees=True)
                neutral_antennas = [-0.1745, 0.1745]  # ~10° offset to reduce shaking
                neutral_body_yaw = 0.0

                # Use goto_target directly on the robot
                self.current_robot.goto_target(
                    head=neutral_head_pose,
                    antennas=neutral_antennas,
                    duration=2.0,
                    body_yaw=neutral_body_yaw,
                )

                logger.info("Reset to neutral position completed")

            except Exception as e:
                logger.error(f"Failed to reset to neutral position: {e}")

    def get_status(self) -> Dict[str, Any]:
        """Return a lightweight status snapshot for observability."""
        with self._status_lock:
            pose_snapshot = clone_full_body_pose(self._last_commanded_pose)
            gaze_command = self._last_gaze_command
            voice_active = self._voice_orient_turn_active
            settled_since = self._voice_settled_since
            freq_snapshot = LoopFrequencyStats(
                mean=self._freq_snapshot.mean,
                m2=self._freq_snapshot.m2,
                min_freq=self._freq_snapshot.min_freq,
                count=self._freq_snapshot.count,
                last_freq=self._freq_snapshot.last_freq,
                potential_freq=self._freq_snapshot.potential_freq,
            )

        head_matrix = pose_snapshot[0].tolist() if pose_snapshot else None
        antennas = pose_snapshot[1] if pose_snapshot else None
        body_yaw = pose_snapshot[2] if pose_snapshot else None

        return {
            "queue_size": len(self.move_queue),
            "is_listening": self._is_listening,
            "breathing_active": self._breathing_active,
            "supervised_shadow": self.supervised_shadow,
            "stationary": self._stationary,
            "head_tracking_active": self._head_tracking,
            "exclusive_group_gaze_active": self._exclusive_group_gaze,
            "operator_mode": self._operator_mode,
            "offscreen_gate": self._operator_offscreen,
            "voice_orientation_active": voice_active,
            "voice_orientation_reached": voice_active
            and settled_since is not None
            and self._now() - settled_since >= _SETTLED_HOLD_S,
            "head_smoke_result": self._head_smoke_result,
            "voice_trial_result": self._voice_trial_result,
            "voice_trial_phase": self._voice_trial_phase(),
            "motor_gate": self._motor_gate,
            "robot_side_hold_ready": self._robot_side_hold_ready,
            "motion_fault": self._motion_fault,
            "motion_hold": self._motion_hold,
            "gaze_rejection": self._motion_fault
            or ("sdk_set_target_failed" if self._control_write_failed else self._gaze_rejection),
            "gesture_active": self.group_gaze_motion_busy(),
            "worker_running": self._thread is not None and self._thread.is_alive(),
            "last_gaze_command": (
                {"track_id": gaze_command[0], "observation_mono": gaze_command[1], "submitted_mono": gaze_command[2]}
                if gaze_command is not None
                else None
            ),
            "last_commanded_pose": {
                "head": head_matrix,
                "antennas": antennas,
                "body_yaw": body_yaw,
            },
            "loop_frequency": {
                "last": freq_snapshot.last_freq,
                "mean": freq_snapshot.mean,
                "min": freq_snapshot.min_freq,
                "potential": freq_snapshot.potential_freq,
                "samples": freq_snapshot.count,
            },
        }

    def working_loop(self) -> None:
        """Run the primary-move control loop with a single set_target() call per tick."""
        logger.debug("Starting enhanced movement control loop (60Hz)")

        loop_count = 0
        prev_loop_start = self._now()
        print_interval_loops = max(1, int(self.target_frequency * 2))
        freq_stats = self._freq_stats

        while not self._stop_event.is_set():
            loop_start = self._now()
            loop_count += 1

            if loop_count > 1:
                freq_stats = self._update_frequency_stats(loop_start, prev_loop_start, freq_stats)
            prev_loop_start = loop_start

            # 1) Poll external commands
            self._poll_signals(loop_start)
            self._auto_clear_connection_fault(loop_start)
            self._continuous_rearm(loop_start)
            if loop_start - self._motor_gate_sample_at >= 0.25:
                self._read_motor_gate(loop_start)

            # 2) Manage the primary move queue (start new move, end finished move, breathing)
            if self._motion_fault is None and not (self.supervised_voice_trial or self._awaiting_first_operator_aim):
                self._update_primary_motion(loop_start)

            # 3) Build the primary full-body pose for this tick
            head, antennas, body_yaw = self._get_primary_pose(loop_start)
            head, antennas, body_yaw = self._apply_head_tracking((head, antennas, body_yaw), loop_start)

            # 4) Apply listening antenna freeze or blend-back
            antennas_cmd = antennas if self._supervised_head_test else self._calculate_blended_antennas(antennas)

            # 5) Single set_target call - the only control point
            self._issue_control_command(head, antennas_cmd, body_yaw)

            # 6) Adaptive sleep to align to next tick, then publish shared state
            sleep_time, freq_stats = self._schedule_next_tick(loop_start, freq_stats)
            self._publish_shared_state()
            self._record_frequency_snapshot(freq_stats)

            # 7) Periodic telemetry on loop frequency
            self._maybe_log_frequency(loop_count, print_interval_loops, freq_stats)

            if sleep_time > 0:
                time.sleep(sleep_time)

        if self._voice_trial is not None:
            with self._status_lock:
                self._finish_voice_trial("movement_worker_stopped", self._now())
        logger.debug("Movement control loop stopped")
