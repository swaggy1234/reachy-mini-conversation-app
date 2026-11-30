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
import math
import time
import logging
import threading
from queue import Empty, Queue
from typing import Any, Dict, Tuple
from collections import deque
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from reachy_mini import ReachyMini
from reachy_mini.utils import create_head_pose
from reachy_mini.motion.move import Move
from reachy_mini.utils.interpolation import linear_pose_interpolation
from reachy_mini_conversation_app.attention.group_gaze import GlanceLease
from reachy_mini_conversation_app.head_control import TrackingAxis, TrackingSettings


logger = logging.getLogger(__name__)

# Configuration constants
CONTROL_LOOP_FREQUENCY_HZ = 60.0  # Hz - Target frequency for the movement control loop

# Type definitions
FullBodyPose = Tuple[NDArray[np.float32], Tuple[float, float], float]  # (head_pose_4x4, antennas, body_yaw)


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
    ):
        """Initialize movement manager."""
        self.current_robot = current_robot
        self._head_tracking = False
        self.tracking_settings = tracking_settings or TrackingSettings()
        self._tracking_yaw = TrackingAxis(self.tracking_settings, self.tracking_settings.yaw_limit)
        self._tracking_pitch = TrackingAxis(self.tracking_settings, self.tracking_settings.pitch_limit)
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
        self._tracking_body = TrackingAxis(TrackingSettings(kp=2.0, max_speed=0.3, max_acceleration=0.6), 1.0)
        self._tracking_tick: float | None = None
        self._tracking_resume_after = 0.0
        # Sentinel person id + deadline for offscreen voice aims (same controller as faces).
        self._voice_orient_person_id = -2
        self._voice_orient_deadline = 0.0
        # One wake → at most one committed voice turn until cancel / face handoff / timeout.
        self._voice_orient_turn_active = False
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
        self._thread: threading.Thread | None = None
        self._is_listening = False
        self._is_speaking = False
        self._last_commanded_pose: FullBodyPose = clone_full_body_pose(self.state.last_primary_pose)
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

    def clear_move_queue(self) -> None:
        """Stop the active move and discard any queued primary moves.

        Thread-safe: executed by the worker thread via the command queue.
        """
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

        return self._now() - last_activity >= self.idle_inactivity_delay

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

    def set_head_tracking(self, enabled: bool) -> None:
        """Start or stop following the user's face; thread-safe via the command queue."""
        self._command_queue.put(("set_head_tracking", enabled))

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
    ) -> dict[str, Any]:
        """Publish a bounded world-yaw step (offscreen voice) via the face controller.

        Reuses TrackingAxis speed/accel/limit clamps. Does not add a second motor
        writer. ``person_id`` defaults to the voice sentinel (``-2``); the next
        real face observation clears the voice hold. One committed turn per wake
        until cancel / face handoff / hold timeout.
        """
        from reachy_mini_conversation_app.attention.voice_orient_policy import (
            plan_clamped_voice_yaw,
            voice_orient_max_step_rad,
        )

        result: dict[str, Any] = {"ok": False, "published": False}
        if not all(math.isfinite(float(v)) for v in (yaw, pitch, hold_s)):
            result["decision"] = "reject_nonfinite"
            return result
        yaw_lim = float(self.tracking_settings.yaw_limit)
        pitch_lim = float(self.tracking_settings.pitch_limit)
        step_cap = float(voice_orient_max_step_rad() if max_step_rad is None else max_step_rad)
        current = self.current_tracking_yaw()
        plan = plan_clamped_voice_yaw(
            current_yaw_rad=current,
            proposed_world_yaw_rad=float(yaw),
            max_step_rad=step_cap,
            yaw_limit_rad=yaw_lim,
        )
        result.update(plan)
        if not plan.get("ok"):
            return result
        yaw_c = float(plan["commanded_yaw_rad"])
        pitch_c = max(-pitch_lim, min(pitch_lim, float(pitch)))
        hold = max(0.5, min(4.0, float(hold_s)))
        pid = int(self._voice_orient_person_id if person_id is None else person_id)
        now = time.monotonic()
        with self._status_lock:
            if not self._head_tracking:
                result["decision"] = "reject_tracking_off"
                return result
            # Face currently held: do not fight face-follow with a voice turn.
            if (
                self._tracking_person is not None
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
            self._tracking_person = pid
            self._tracking_seen = now
            self._voice_orient_deadline = now + hold
            self._voice_orient_turn_active = True
            self._tracking_observation = (pid, yaw_c, pitch_c, now)
            self._group_glance = None
        self.state.update_activity()
        result["published"] = True
        result["decision"] = "published_step"
        logger.info(
            "MovementManager voice-orient proposed=%.3f commanded=%.3f "
            "(%.1f°) step=%.1f° hold=%.1fs limit=%.2f",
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
        if (
            self._tracking_observation is not None
            and self._tracking_observation[0] == self._voice_orient_person_id
        ):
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

    def update_tracking_faces(
        self,
        faces: list[tuple[int, float, float]],
        timestamp: float,
        captured_head: NDArray[np.float64] | None = None,
        preferred_person: int | None = None,
        *,
        group_glance: GlanceLease | None = None,
    ) -> None:
        """Publish a calibrated aim from the detector thread without commanding motion."""
        with self._status_lock:
            if not self._head_tracking or not faces:
                return
            generation = self._tracking_generation
            # While a voice search is active, prefer any newly visible face
            # (hand off from offscreen DoA to normal face centering).
            voice_searching = time.monotonic() < self._voice_orient_deadline
            selected = next((face for face in faces if face[0] == preferred_person), None)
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
        pitch = math.atan2(-float(pose[2, 0]), math.hypot(float(pose[2, 1]), float(pose[2, 2])))
        if not all(math.isfinite(value) for value in (yaw, pitch, timestamp)):
            logger.warning("Ignoring nonfinite face-tracking observation")
            return
        # Detection and the camera projection can take longer than the aim stays valid.
        # Keep the captured geometry, but let the controller follow an aim that just arrived.
        published = time.monotonic()
        fresh_at = published if 0 <= published - timestamp < 5 else timestamp
        with self._status_lock:
            if group_glance is not None and (
                group_glance.started <= self._group_glance_cancelled_at
                or published >= group_glance.expires
                or self.group_gaze_motion_busy()
            ):
                return
            if self._head_tracking and self._tracking_generation == generation:
                self._group_glance = group_glance
                self._tracking_person = person
                self._tracking_seen = timestamp
                self._tracking_observation = (person, yaw, pitch, fresh_at)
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
        if command == "queue_move":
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
        elif command == "set_head_tracking":
            enabled = bool(payload)
            if self._head_tracking == enabled:
                return
            try:
                # The app must acquire sole tracking ownership before publishing targets.
                self.current_robot.stop_head_tracking()
                if enabled:
                    self.current_robot.disable_wobbling()
                    self.current_robot.set_automatic_body_yaw(False)
                head = self.current_robot.get_current_head_pose() if enabled else self._last_commanded_pose[0]
            except Exception as e:
                logger.warning("Head-tracking toggle failed: %s", e)
                return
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
        elif command == "search_for_face":
            if self._head_tracking and self._gaze_mode == "holding":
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
            self.state.current_move = None
            self.state.move_start_time = None

            if self.move_queue:
                self.state.current_move = self.move_queue.popleft()
                self.state.move_start_time = current_time
                if self._tracking_active and not isinstance(self.state.current_move, BreathingMove):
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
            self.state.current_move is None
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
        move = self.state.current_move
        if move is not None and not isinstance(move, BreathingMove):
            self._tracking_active = False
            self._base_assisting = False
            self._tracking_tick = None
            self._tracking_resume_after = now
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
                math.atan2(-float(head[2, 0]), math.hypot(float(head[2, 1]), float(head[2, 2])))
            )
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
        voice_hold = (
            observation is not None
            and observation[0] == voice_pid
            and now < voice_deadline
        )
        if (
            observation is not None
            and observation[0] == voice_pid
            and now >= voice_deadline
            and self._voice_orient_turn_active
        ):
            # Hold expired with no face: drop synthetic aim → comfort holding.
            with self._status_lock:
                self._clear_voice_orient_locked()
            observation = self._tracking_observation
            voice_hold = False
        fresh = (
            observation is not None
            and (group_glance is None or now < group_glance.expires)
            and self._tracking_resume_after <= observation[3] <= now
            and (
                now - observation[3] <= self.tracking_settings.stale_after
                or voice_hold
            )
        )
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
                if person != self._tracking_applied_person:
                    self._tracking_yaw.clear_error()
                    self._tracking_pitch.clear_error()
                    self._tracking_applied_person = person
            elif self._gaze_mode == "holding":
                # No fresh face: ease back to centered upright instead of freezing tilted.
                yaw_target = self._tracking_body.position
                pitch_target = 0.0
            yaw = self._tracking_yaw.step(yaw_target, dt)
            pitch = self._tracking_pitch.step(pitch_target, dt)
            # Head yaw is world-relative: rotating the base beneath it relieves
            # neck twist without rotating the camera away from the face.
            neck_yaw = yaw - self._tracking_body.position
            if yaw_target is None or (fresh and group_glance is not None):
                self._base_assisting = False
            elif abs(neck_yaw) >= math.radians(20):
                self._base_assisting = True
            elif abs(neck_yaw) <= math.radians(8):
                self._base_assisting = False
            body = self._tracking_body.step(yaw if self._base_assisting else None, dt)
        # Never carry side-tilt (roll) from idle/emotion poses into gaze.
        head[:3, :3] = create_head_pose(roll=0.0, pitch=pitch, yaw=yaw, degrees=False)[:3, :3]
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

    def _issue_control_command(
        self, head: NDArray[np.float32], antennas: Tuple[float, float], body_yaw: float
    ) -> None:
        """Send the pose to the robot with throttled error logging."""
        try:
            self.current_robot.set_target(head=head, antennas=antennas, body_yaw=body_yaw)
        except Exception as e:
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
        else:
            with self._status_lock:
                self._last_commanded_pose = clone_full_body_pose((head, antennas, body_yaw))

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

    def start(self) -> None:
        """Start the worker thread that drives the 60 Hz control loop."""
        if self._thread is not None and self._thread.is_alive():
            logger.warning("Move worker already running; start() ignored")
            return
        head = np.asarray(self.current_robot.get_current_head_pose(), dtype=np.float32)
        joints, antennas = self.current_robot.get_current_joint_positions()
        if head.shape != (4, 4) or len(joints) != 7 or len(antennas) != 2:
            raise RuntimeError("Cannot start movement without a valid current robot pose")
        self.state.last_primary_pose = (head.copy(), (float(antennas[0]), float(antennas[1])), float(joints[0]))
        self._last_commanded_pose = clone_full_body_pose(self.state.last_primary_pose)
        self._stop_event.clear()
        self._thread = threading.Thread(target=self.working_loop, daemon=True)
        self._thread.start()
        logger.debug("Move worker started")

    def stop(self, reset_to_neutral: bool = True) -> None:
        """Request the worker thread to stop and wait for it to exit.

        Optionally resets the robot to a neutral position after stopping.
        """
        if self._thread is None or not self._thread.is_alive():
            logger.debug("Move worker not running; stop() ignored")
            return

        if reset_to_neutral:
            logger.info("Stopping movement manager and resetting to neutral position...")
        else:
            logger.info("Stopping movement manager...")

        # Clear any queued moves and stop current move
        self.clear_move_queue()

        # Stop the worker thread first so it doesn't interfere
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        logger.debug("Move worker stopped")

        if self._head_tracking:
            try:
                self.current_robot.stop_head_tracking()
            except Exception as e:
                logger.warning("Failed to stop head tracking: %s", e)
        with self._status_lock:
            self._head_tracking = False
            self._tracking_generation += 1
            self._tracking_observation = None
            self._tracking_person = None
        self._tracking_active = False
        self._tracking_tick = None

        if not reset_to_neutral:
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

            # 2) Manage the primary move queue (start new move, end finished move, breathing)
            self._update_primary_motion(loop_start)

            # 3) Build the primary full-body pose for this tick
            head, antennas, body_yaw = self._get_primary_pose(loop_start)
            head, antennas, body_yaw = self._apply_head_tracking((head, antennas, body_yaw), loop_start)

            # 4) Apply listening antenna freeze or blend-back
            antennas_cmd = self._calculate_blended_antennas(antennas)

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

        logger.debug("Movement control loop stopped")
